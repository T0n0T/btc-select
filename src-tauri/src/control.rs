//! Restricted local control endpoint for external agents.
//!
//! The listener only exists while at least one valid research grant under
//! `<data>/research/grants/*.json` or the separate indicator grant at
//! `<data>/indicator-agent/grant.json` is present. Requests are validated
//! structurally and by method allow-list, scope, size/rate limits and grant
//! token equality. Research methods are forwarded to the Python engine as
//! `agent_request`; the indicator grant is limited to indicator methods.
use crate::protocol::{self, codes, AgentRequest};
use crate::runtime::{self, EndpointPaths};
use serde_json::{json, Value};
use std::{
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const DEFAULT_MAX_CONNECTIONS: usize = 8;
const DEFAULT_READ_RATE: f64 = 20.0;
const DEFAULT_READ_BURST: u32 = 40;
const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(100);
#[cfg(not(windows))]
const CONNECTION_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

static INSTANCE_COUNTER: AtomicU64 = AtomicU64::new(0);

pub trait Dispatcher: Send + Sync + 'static {
    fn dispatch(&self, method: String, params: Value) -> Result<Value, String>;
}

impl<F> Dispatcher for F
where
    F: Fn(String, Value) -> Result<Value, String> + Send + Sync + 'static,
{
    fn dispatch(&self, method: String, params: Value) -> Result<Value, String> {
        self(method, params)
    }
}

/// Bridges the control endpoint to the existing supervised Python `Engine`.
pub struct EngineDispatcher {
    pub engine: crate::engine::Engine,
}

impl Dispatcher for EngineDispatcher {
    fn dispatch(&self, method: String, params: Value) -> Result<Value, String> {
        tauri::async_runtime::block_on(self.engine.request(method, params))
    }
}

#[derive(Clone, Debug)]
pub struct ControlConfig {
    pub max_request_bytes: usize,
    pub max_response_bytes: usize,
    pub max_connections: usize,
    pub read_requests_per_second: f64,
    pub read_burst: u32,
    pub poll_interval: Duration,
    /// Optional root for deterministic tests; production uses the platform
    /// user-private runtime directory.
    pub runtime_root: Option<PathBuf>,
}

impl Default for ControlConfig {
    fn default() -> Self {
        Self {
            max_request_bytes: protocol::DEFAULT_MAX_REQUEST_BYTES,
            max_response_bytes: protocol::DEFAULT_MAX_RESPONSE_BYTES,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            read_requests_per_second: DEFAULT_READ_RATE,
            read_burst: DEFAULT_READ_BURST,
            poll_interval: DEFAULT_POLL_INTERVAL,
            runtime_root: None,
        }
    }
}

struct ReadRateLimiter {
    rate: f64,
    burst: f64,
    bucket: Mutex<Bucket>,
}

struct Bucket {
    tokens: f64,
    last: Instant,
}

impl ReadRateLimiter {
    fn new(rate: f64, burst: u32) -> Self {
        let burst = f64::from(burst.max(1));
        Self {
            rate: rate.max(0.0),
            burst,
            bucket: Mutex::new(Bucket {
                tokens: burst,
                last: Instant::now(),
            }),
        }
    }

    fn allow(&self) -> bool {
        let mut bucket = self
            .bucket
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let now = Instant::now();
        let elapsed = now.duration_since(bucket.last).as_secs_f64();
        bucket.last = now;
        bucket.tokens = (bucket.tokens + elapsed * self.rate).min(self.burst);
        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

struct ServerCore {
    data_dir: PathBuf,
    grants_dir: PathBuf,
    indicator_grant_file: PathBuf,
    instance_id: String,
    config: ControlConfig,
    dispatcher: Arc<dyn Dispatcher>,
    limiter: ReadRateLimiter,
    active: AtomicUsize,
    listening: AtomicBool,
    stop: AtomicBool,
    status: Box<dyn Fn() -> &'static str + Send + Sync>,
}

pub struct ControlServer {
    stop: Arc<AtomicBool>,
    supervisor: Option<JoinHandle<()>>,
}

impl ControlServer {
    pub fn start(
        config: ControlConfig,
        data_dir: &Path,
        dispatcher: Arc<dyn Dispatcher>,
        status: impl Fn() -> &'static str + Send + Sync + 'static,
    ) -> Result<Self, String> {
        let canonical = fs::canonicalize(data_dir)
            .map_err(|_| format!("数据目录不可用：{}", data_dir.display()))?;
        let instance_id = new_instance_id();
        #[allow(unused_mut)]
        let mut paths = runtime::endpoint_paths(&canonical, config.runtime_root.as_deref())?;
        #[cfg(windows)]
        {
            // A per-instance name prevents another local process from
            // pre-creating our pipe name; the discovery file is user-private.
            paths.address = format!(
                r"\\.\pipe\btc-select-{}-{instance_id}",
                runtime::instance_key(&canonical)
            );
        }
        runtime::ensure_runtime_dir(&paths, config.runtime_root.as_deref())?;
        let stop = Arc::new(AtomicBool::new(false));
        let core = Arc::new(ServerCore {
            grants_dir: canonical.join("research").join("grants"),
            indicator_grant_file: runtime::indicator_grant_path(&canonical),
            data_dir: canonical,
            instance_id,
            limiter: ReadRateLimiter::new(config.read_requests_per_second, config.read_burst),
            config,
            dispatcher,
            active: AtomicUsize::new(0),
            listening: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            status: Box::new(status),
        });
        write_endpoint(&paths, &core, false);
        let supervisor_core = core.clone();
        let supervisor_stop = stop.clone();
        let supervisor = thread::Builder::new()
            .name("btc-select-control-supervisor".into())
            .spawn(move || supervise(supervisor_core, paths, supervisor_stop))
            .map_err(|_| "无法启动本机接入监督线程".to_owned())?;
        Ok(Self {
            stop,
            supervisor: Some(supervisor),
        })
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.supervisor.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ControlServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn new_instance_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let count = INSTANCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let seed = format!("{}:{}:{}", std::process::id(), nanos, count);
    let first = runtime::fnv1a64(seed.as_bytes());
    let second = runtime::fnv1a64(format!("{seed}:instance").as_bytes());
    format!("{first:016x}{second:016x}")
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn grant_file_present(path: &Path) -> bool {
    fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && meta.len() <= protocol::MAX_GRANT_BYTES as u64)
        && fs::read(path).is_ok_and(|bytes| protocol::parse_grant(&bytes).is_ok())
}

fn grants_present(grants_dir: &Path, indicator_grant_file: &Path) -> bool {
    let Ok(entries) = fs::read_dir(grants_dir) else {
        return grant_file_present(indicator_grant_file);
    };
    let research_present = entries.flatten().any(|entry| {
        let path = entry.path();
        path.extension().and_then(|value| value.to_str()) == Some("json")
            && entry
                .metadata()
                .is_ok_and(|meta| meta.is_file() && meta.len() <= protocol::MAX_GRANT_BYTES as u64)
            && fs::read(&path).is_ok_and(|bytes| {
                protocol::parse_grant(&bytes)
                    .is_ok_and(|grant| grant.grant_id != protocol::INDICATOR_GRANT_ID)
            })
    });
    research_present || grant_file_present(indicator_grant_file)
}

fn write_endpoint(paths: &EndpointPaths, core: &ServerCore, listening: bool) {
    let payload = json!({
        "protocol_version": protocol::PROTOCOL_VERSION,
        "instance_id": core.instance_id,
        "pid": std::process::id(),
        "data_dir": core.data_dir.to_string_lossy(),
        "endpoint": paths.address,
        "transport": paths.transport,
        "engine_status": (core.status)(),
        "listening": listening,
        "updated_at": now_unix(),
    });
    if let Ok(bytes) = serde_json::to_vec(&payload) {
        let _ = atomic_write_private(&paths.endpoint_file, &bytes);
    }
}

pub(crate) fn atomic_write_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "endpoint".into());
    let temp = path.with_file_name(format!(".{file_name}.{}.tmp", std::process::id()));
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let result = (|| -> io::Result<()> {
        let mut file = options.open(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
        return result;
    }
    if fs::rename(&temp, path).is_ok() {
        return Ok(());
    }
    let _ = fs::remove_file(path);
    let renamed = fs::rename(&temp, path);
    if renamed.is_err() {
        let _ = fs::remove_file(&temp);
    }
    renamed
}

struct ActiveListener {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    #[cfg(unix)]
    socket_path: PathBuf,
    #[cfg(windows)]
    pipe_name: String,
}

impl ActiveListener {
    fn bind(paths: &EndpointPaths, core: &Arc<ServerCore>) -> Result<Self, String> {
        #[cfg(unix)]
        {
            unix_listener::bind(paths, core)
        }
        #[cfg(windows)]
        {
            windows_pipe::bind(paths, core)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (paths, core);
            Err("当前平台不支持本地控制通道".into())
        }
    }

    fn stop_and_join(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        #[cfg(windows)]
        windows_pipe::wake(&self.pipe_name);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        #[cfg(unix)]
        {
            let _ = fs::remove_file(&self.socket_path);
        }
    }
}

fn supervise(core: Arc<ServerCore>, paths: EndpointPaths, stop: Arc<AtomicBool>) {
    let mut listener: Option<ActiveListener> = None;
    let mut last_status: &'static str = "";
    let mut last_listening = false;
    let mut last_bind_error: Option<String> = None;
    while !stop.load(Ordering::SeqCst) {
        let grants = grants_present(&core.grants_dir, &core.indicator_grant_file);
        if grants && listener.is_none() {
            match ActiveListener::bind(&paths, &core) {
                Ok(active) => {
                    last_bind_error = None;
                    core.listening.store(true, Ordering::SeqCst);
                    listener = Some(active);
                }
                Err(error) => {
                    if last_bind_error.as_deref() != Some(error.as_str()) {
                        crate::logger::error("control", format!("无法开启本机接入端点: {error}"));
                        last_bind_error = Some(error);
                    }
                }
            }
        } else if !grants {
            if let Some(active) = listener.take() {
                core.listening.store(false, Ordering::SeqCst);
                active.stop_and_join();
            }
        }
        let status = (core.status)();
        let listening = core.listening.load(Ordering::SeqCst);
        if status != last_status || listening != last_listening {
            write_endpoint(&paths, &core, listening);
            last_status = status;
            last_listening = listening;
        }
        thread::sleep(core.config.poll_interval);
    }
    core.listening.store(false, Ordering::SeqCst);
    core.stop.store(true, Ordering::SeqCst);
    if let Some(active) = listener.take() {
        active.stop_and_join();
    }
    let _ = fs::remove_file(&paths.endpoint_file);
    let _ = fs::remove_dir(&paths.runtime_dir);
}

fn verify_grant(
    core: &ServerCore,
    grant_id: &str,
    token: &str,
) -> Result<protocol::Grant, (&'static str, String)> {
    let unauthorized = || {
        (
            codes::UNAUTHORIZED,
            "本机授权不存在、已撤销或凭据不匹配".to_owned(),
        )
    };
    let path = if grant_id == protocol::INDICATOR_GRANT_ID {
        core.indicator_grant_file.clone()
    } else {
        core.grants_dir.join(format!("{grant_id}.json"))
    };
    let meta = fs::symlink_metadata(&path).map_err(|_| unauthorized())?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(unauthorized());
    }
    if meta.len() > protocol::MAX_GRANT_BYTES as u64 {
        return Err(unauthorized());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != runtime::current_uid() {
            return Err(unauthorized());
        }
    }
    let bytes = fs::read(&path).map_err(|_| unauthorized())?;
    let grant = protocol::parse_grant(&bytes).map_err(|_| unauthorized())?;
    if grant.grant_id != grant_id || !protocol::constant_time_eq(&grant.token, token) {
        return Err(unauthorized());
    }
    let grant_data = runtime::canonical_data_dir(grant.data_dir_path().as_path());
    if grant_data != core.data_dir {
        return Err(unauthorized());
    }
    Ok(grant)
}

fn map_engine_error(error: &str) -> (&'static str, String) {
    if error.contains("请求过多") {
        (codes::QUEUE_FULL, error.to_owned())
    } else if error.contains("超时") {
        (codes::TIMEOUT, error.to_owned())
    } else {
        (codes::ENGINE_UNAVAILABLE, error.to_owned())
    }
}

fn process_request(line: &[u8], core: &ServerCore) -> Value {
    let request: AgentRequest = match protocol::parse_agent_request(line) {
        Ok(request) => request,
        Err(error) => {
            return protocol::error_envelope(
                error.request_id.as_deref(),
                error.code,
                &error.message,
            )
        }
    };
    let grant = match verify_grant(core, &request.grant_id, &request.token) {
        Ok(grant) => grant,
        Err((code, message)) => {
            return protocol::error_envelope(Some(&request.request_id), code, &message);
        }
    };
    let indicator_request = protocol::is_indicator_method(&request.method);
    if !protocol::grant_allows_method(&grant.grant_id, &request.method) {
        return protocol::error_envelope(
            Some(&request.request_id),
            codes::FORBIDDEN,
            "授权范围不能访问该方法",
        );
    }
    if (protocol::is_read_method(&request.method) || indicator_request) && !core.limiter.allow() {
        return protocol::error_envelope(
            Some(&request.request_id),
            codes::RATE_LIMITED,
            "请求过于频繁，请稍后重试",
        );
    }
    let envelope = json!({
        "protocol_version": protocol::PROTOCOL_VERSION,
        "grant_id": request.grant_id,
        "token": request.token,
        "method": request.method,
        "request_id": request.request_id,
        "params": request.params,
    });
    match core
        .dispatcher
        .dispatch("agent_request".to_owned(), envelope)
    {
        Ok(response) => {
            match protocol::validate_business_response(&response, &request.request_id) {
                Ok(()) => response,
                Err(message) => protocol::error_envelope(
                    Some(&request.request_id),
                    codes::ENGINE_UNAVAILABLE,
                    &message,
                ),
            }
        }
        Err(error) => {
            let (code, message) = map_engine_error(&error);
            protocol::error_envelope(Some(&request.request_id), code, &message)
        }
    }
}

trait Connection: Read + Write + Sized {
    fn try_clone_conn(&self) -> io::Result<Self>;
}

#[cfg(unix)]
impl Connection for std::os::unix::net::UnixStream {
    fn try_clone_conn(&self) -> io::Result<Self> {
        self.try_clone()
    }
}

#[cfg(windows)]
impl Connection for fs::File {
    fn try_clone_conn(&self) -> io::Result<Self> {
        self.try_clone()
    }
}

enum LineOutcome {
    Line(Vec<u8>),
    TooLong,
    Eof,
}

fn read_line_limited<R: BufRead>(reader: &mut R, max: usize) -> io::Result<LineOutcome> {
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

fn write_response<W: Write>(writer: &mut W, response: &Value, max: usize) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(response).map_err(io::Error::other)?;
    if bytes.len() > max {
        let error = protocol::error_envelope(None, codes::ENGINE_UNAVAILABLE, "响应超过大小上限");
        bytes = serde_json::to_vec(&error).map_err(io::Error::other)?;
    }
    bytes.push(b'\n');
    writer.write_all(&bytes)?;
    writer.flush()
}

struct ActiveConnectionGuard(Arc<ServerCore>);

impl Drop for ActiveConnectionGuard {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

fn start_connection<S: Connection + Send + 'static>(mut stream: S, core: Arc<ServerCore>) {
    let current = core.active.fetch_add(1, Ordering::SeqCst);
    if current >= core.config.max_connections {
        core.active.fetch_sub(1, Ordering::SeqCst);
        let error = protocol::error_envelope(None, codes::QUEUE_FULL, "本机接入连接数已达上限");
        let _ = write_response(&mut stream, &error, core.config.max_response_bytes);
        return;
    }
    let guard = ActiveConnectionGuard(core.clone());
    let _ = thread::Builder::new()
        .name("btc-select-control-conn".into())
        .spawn(move || {
            let _guard = guard;
            handle_connection(stream, &core);
        });
}

fn handle_connection<S: Connection>(stream: S, core: &Arc<ServerCore>) {
    let Ok(clone) = stream.try_clone_conn() else {
        return;
    };
    let mut reader = BufReader::new(clone);
    let mut writer = stream;
    loop {
        if !core.listening.load(Ordering::SeqCst) || core.stop.load(Ordering::SeqCst) {
            break;
        }
        let line = match read_line_limited(&mut reader, core.config.max_request_bytes) {
            Ok(LineOutcome::Line(line)) => line,
            Ok(LineOutcome::Eof) => break,
            Ok(LineOutcome::TooLong) => {
                let error =
                    protocol::error_envelope(None, codes::REQUEST_TOO_LARGE, "请求超过大小上限");
                let _ = write_response(&mut writer, &error, core.config.max_response_bytes);
                break;
            }
            Err(_) => break,
        };
        let response = process_request(&line, core);
        if write_response(&mut writer, &response, core.config.max_response_bytes).is_err() {
            break;
        }
    }
}

#[cfg(unix)]
mod unix_listener {
    use super::*;
    use std::os::unix::{
        fs::PermissionsExt,
        net::{UnixListener, UnixStream},
    };

    pub fn bind(paths: &EndpointPaths, core: &Arc<ServerCore>) -> Result<ActiveListener, String> {
        let socket_path = PathBuf::from(&paths.address);
        match fs::symlink_metadata(&socket_path) {
            Ok(meta) => {
                use std::os::unix::fs::FileTypeExt;
                if !meta.file_type().is_socket() {
                    return Err("端点路径已存在且不是套接字".into());
                }
                fs::remove_file(&socket_path).map_err(|_| "无法清理残留套接字".to_owned())?;
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(_) => return Err("无法检查套接字路径".to_owned()),
        }
        let listener =
            UnixListener::bind(&socket_path).map_err(|_| "无法创建本地套接字".to_owned())?;
        fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600))
            .map_err(|_| "无法设置套接字权限".to_owned())?;
        listener
            .set_nonblocking(true)
            .map_err(|_| "无法配置本地套接字".to_owned())?;
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let thread_core = core.clone();
        let thread = thread::Builder::new()
            .name("btc-select-control-accept".into())
            .spawn(move || {
                while !thread_stop.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            if thread_stop.load(Ordering::SeqCst) {
                                drop(stream);
                                break;
                            }
                            if let Ok(stream) = configure(stream) {
                                if !peer_is_current_user(&stream) {
                                    let mut stream = stream;
                                    let error = protocol::error_envelope(
                                        None,
                                        codes::UNAUTHORIZED,
                                        "本机连接用户身份不匹配",
                                    );
                                    let _ = write_response(
                                        &mut stream,
                                        &error,
                                        thread_core.config.max_response_bytes,
                                    );
                                    continue;
                                }
                                start_connection(stream, thread_core.clone());
                            }
                        }
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(15));
                        }
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                        Err(_) => break,
                    }
                }
            })
            .map_err(|_| "无法启动本地套接字接受线程".to_owned())?;
        Ok(ActiveListener {
            stop,
            thread: Some(thread),
            socket_path,
        })
    }

    fn configure(stream: UnixStream) -> io::Result<UnixStream> {
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(CONNECTION_IDLE_TIMEOUT))?;
        stream.set_write_timeout(Some(CONNECTION_IDLE_TIMEOUT))?;
        Ok(stream)
    }

    #[cfg(target_os = "linux")]
    fn peer_is_current_user(stream: &UnixStream) -> bool {
        use std::ffi::c_void;
        use std::os::unix::io::AsRawFd;
        #[repr(C)]
        struct Ucred {
            pid: i32,
            uid: u32,
            gid: u32,
        }
        extern "C" {
            fn getsockopt(
                fd: i32,
                level: i32,
                option: i32,
                value: *mut c_void,
                length: *mut u32,
            ) -> i32;
        }
        const SOL_SOCKET: i32 = 1;
        const SO_PEERCRED: i32 = 17;
        let mut credentials = Ucred {
            pid: 0,
            uid: u32::MAX,
            gid: 0,
        };
        let mut length = std::mem::size_of::<Ucred>() as u32;
        // SAFETY: credentials/length are valid writable pointers of the sizes passed.
        let result = unsafe {
            getsockopt(
                stream.as_raw_fd(),
                SOL_SOCKET,
                SO_PEERCRED,
                &mut credentials as *mut Ucred as *mut c_void,
                &mut length,
            )
        };
        result == 0
            && length as usize == std::mem::size_of::<Ucred>()
            && credentials.uid == runtime::current_uid()
    }

    #[cfg(not(target_os = "linux"))]
    fn peer_is_current_user(_stream: &UnixStream) -> bool {
        true
    }
}

#[cfg(windows)]
mod windows_pipe {
    use super::*;
    use std::{ffi::c_void, os::windows::io::FromRawHandle};

    type Handle = *mut c_void;
    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const OPEN_EXISTING: u32 = 3;
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_USER_CLASS: u32 = 1;
    const SDDL_REVISION_1: u32 = 1;
    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
    const PIPE_TYPE_BYTE: u32 = 0;
    const PIPE_READMODE_BYTE: u32 = 0;
    const PIPE_WAIT: u32 = 0;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 0x0000_0008;
    const PIPE_UNLIMITED_INSTANCES: u32 = 255;
    const ERROR_PIPE_CONNECTED: u32 = 535;

    #[repr(C)]
    struct SecurityAttributes {
        length: u32,
        security_descriptor: *mut c_void,
        inherit_handle: i32,
    }

    struct SecurityDescriptor(*mut c_void);
    // The security descriptor is immutable after creation and shared by pipes.
    unsafe impl Send for SecurityDescriptor {}
    unsafe impl Sync for SecurityDescriptor {}

    impl Drop for SecurityDescriptor {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: allocated by ConvertStringSecurityDescriptorToSecurityDescriptorW.
                unsafe {
                    LocalFree(self.0);
                }
            }
        }
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(process: Handle, access: u32, token: *mut Handle) -> i32;
        fn GetTokenInformation(
            token: Handle,
            class: u32,
            info: *mut c_void,
            length: u32,
            return_length: *mut u32,
        ) -> i32;
        fn ConvertSidToStringSidW(sid: *mut c_void, string_sid: *mut *mut u16) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl: *const u16,
            revision: u32,
            descriptor: *mut *mut c_void,
            size: *mut u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn LocalFree(memory: *mut c_void) -> *mut c_void;
        fn CloseHandle(handle: Handle) -> i32;
        fn CreateNamedPipeW(
            name: *const u16,
            open_mode: u32,
            pipe_mode: u32,
            max_instances: u32,
            out_buffer_size: u32,
            in_buffer_size: u32,
            default_timeout: u32,
            security_attributes: *mut SecurityAttributes,
        ) -> Handle;
        fn ConnectNamedPipe(handle: Handle, overlapped: *mut c_void) -> i32;
        fn DisconnectNamedPipe(handle: Handle) -> i32;
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            security: *mut c_void,
            creation: u32,
            flags: u32,
            template: Handle,
        ) -> Handle;
        fn GetLastError() -> u32;
    }

    fn wide(value: &str) -> Vec<u16> {
        value.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn current_user_sid() -> Result<String, String> {
        let mut token: Handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer; GetCurrentProcess is a pseudo handle.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
            return Err("无法读取当前用户令牌".into());
        }
        let result = (|| -> Result<String, String> {
            let mut length: u32 = 0;
            // SAFETY: first call queries required buffer length.
            unsafe {
                GetTokenInformation(
                    token,
                    TOKEN_USER_CLASS,
                    std::ptr::null_mut(),
                    0,
                    &mut length,
                )
            };
            if length == 0 {
                return Err("无法确定用户标识长度".into());
            }
            let words = ((length as usize) + std::mem::size_of::<usize>() - 1)
                / std::mem::size_of::<usize>();
            let mut buffer = vec![0usize; words.max(1)];
            // SAFETY: buffer is aligned and at least `length` bytes.
            let ok = unsafe {
                GetTokenInformation(
                    token,
                    TOKEN_USER_CLASS,
                    buffer.as_mut_ptr() as *mut c_void,
                    length,
                    &mut length,
                )
            };
            if ok == 0 {
                return Err("无法读取当前用户标识".into());
            }
            // TOKEN_USER starts with SID_AND_ATTRIBUTES whose first member is PSID.
            // SAFETY: buffer holds a SID_AND_ATTRIBUTES structure.
            let sid = unsafe { *(buffer.as_ptr() as *const *mut c_void) };
            let mut sid_string: *mut u16 = std::ptr::null_mut();
            // SAFETY: sid points into `buffer`, alive until conversion completes.
            if unsafe { ConvertSidToStringSidW(sid, &mut sid_string) } == 0 || sid_string.is_null()
            {
                return Err("无法转换当前用户标识".into());
            }
            let mut len = 0usize;
            // SAFETY: sid_string is NUL-terminated allocated by Windows.
            while unsafe { *sid_string.add(len) } != 0 {
                len += 1;
            }
            let text =
                String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(sid_string, len) });
            // SAFETY: LocalFree matches ConvertSidToStringSidW allocation.
            unsafe {
                LocalFree(sid_string as *mut c_void);
            }
            Ok(text)
        })();
        // SAFETY: token was opened by OpenProcessToken.
        unsafe {
            CloseHandle(token);
        }
        result
    }

    fn security_descriptor() -> Result<SecurityDescriptor, String> {
        let sid = current_user_sid()?;
        let sddl = format!("D:P(A;;GA;;;{sid})");
        let sddl_wide = wide(&sddl);
        let mut descriptor: *mut c_void = std::ptr::null_mut();
        // SAFETY: sddl_wide is a NUL-terminated string and descriptor is writable.
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl_wide.as_ptr(),
                SDDL_REVISION_1,
                &mut descriptor,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 || descriptor.is_null() {
            return Err("无法创建仅限当前用户的管道权限".into());
        }
        Ok(SecurityDescriptor(descriptor))
    }

    fn create_instance(
        name_wide: &[u16],
        descriptor: &SecurityDescriptor,
        first: bool,
    ) -> Result<Handle, String> {
        let mut attributes = SecurityAttributes {
            length: std::mem::size_of::<SecurityAttributes>() as u32,
            security_descriptor: descriptor.0,
            inherit_handle: 0,
        };
        let open_mode = PIPE_ACCESS_DUPLEX
            | if first {
                FILE_FLAG_FIRST_PIPE_INSTANCE
            } else {
                0
            };
        let pipe_mode =
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS;
        // SAFETY: name_wide is NUL-terminated; attributes stays alive for the call.
        let handle = unsafe {
            CreateNamedPipeW(
                name_wide.as_ptr(),
                open_mode,
                pipe_mode,
                PIPE_UNLIMITED_INSTANCES,
                64 * 1024,
                64 * 1024,
                0,
                &mut attributes,
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            // SAFETY: GetLastError has no preconditions.
            Err(format!(
                "无法创建本机命名管道（系统错误 {}）",
                unsafe { GetLastError() }
            ))
        } else {
            Ok(handle)
        }
    }

    pub fn wake(pipe_name: &str) {
        let name = wide(pipe_name);
        for _ in 0..10 {
            // SAFETY: name is a valid NUL-terminated string.
            let handle = unsafe {
                CreateFileW(
                    name.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    0,
                    std::ptr::null_mut(),
                    OPEN_EXISTING,
                    0,
                    std::ptr::null_mut(),
                )
            };
            if handle != INVALID_HANDLE_VALUE {
                // SAFETY: handle was just opened.
                unsafe {
                    CloseHandle(handle);
                }
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    pub fn bind(paths: &EndpointPaths, core: &Arc<ServerCore>) -> Result<ActiveListener, String> {
        let name_wide = wide(&paths.address);
        let descriptor = security_descriptor()?;
        let first_handle = create_instance(&name_wide, &descriptor, true)?;
        let first_raw = first_handle as usize;
        drop(descriptor);
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let thread_core = core.clone();
        let pipe_name = paths.address.clone();
        let thread = thread::Builder::new()
            .name("btc-select-control-accept".into())
            .spawn(move || {
                let Ok(descriptor) = security_descriptor() else {
                    // SAFETY: first_handle is owned by this thread on entry.
                    unsafe {
                        CloseHandle(first_raw as Handle);
                    }
                    return;
                };
                let mut handle = first_raw as Handle;
                loop {
                    if thread_stop.load(Ordering::SeqCst) {
                        // SAFETY: handle is our open pipe instance.
                        unsafe {
                            DisconnectNamedPipe(handle);
                            CloseHandle(handle);
                        }
                        break;
                    }
                    // SAFETY: handle is a valid pipe server instance.
                    let connected = unsafe { ConnectNamedPipe(handle, std::ptr::null_mut()) };
                    if thread_stop.load(Ordering::SeqCst) {
                        // SAFETY: handle is our open pipe instance.
                        unsafe {
                            DisconnectNamedPipe(handle);
                            CloseHandle(handle);
                        }
                        break;
                    }
                    if connected == 0 {
                        // SAFETY: GetLastError has no preconditions.
                        let error = unsafe { GetLastError() };
                        if error != ERROR_PIPE_CONNECTED {
                            // SAFETY: handle is our open pipe instance.
                            unsafe {
                                CloseHandle(handle);
                            }
                            match create_instance(&name_wide, &descriptor, false) {
                                Ok(next) => {
                                    handle = next;
                                    thread::sleep(Duration::from_millis(20));
                                    continue;
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    // SAFETY: connected instance is exclusively ours now.
                    let stream = unsafe { fs::File::from_raw_handle(handle) };
                    match create_instance(&name_wide, &descriptor, false) {
                        Ok(next) => handle = next,
                        Err(_) => {
                            start_connection(stream, thread_core.clone());
                            break;
                        }
                    }
                    start_connection(stream, thread_core.clone());
                }
            })
            .map_err(|_| "无法启动命名管道接受线程".to_owned())?;
        Ok(ActiveListener {
            stop,
            thread: Some(thread),
            pipe_name,
        })
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    use std::sync::atomic::AtomicUsize as TestAtomicUsize;

    static TEST_COUNTER: TestAtomicUsize = TestAtomicUsize::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "btc-select-control-{tag}-{}-{}",
                std::process::id(),
                TEST_COUNTER.fetch_add(1, Ordering::SeqCst)
            ));
            fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct Harness {
        dir: TestDir,
        data: PathBuf,
        paths: EndpointPaths,
        calls: Arc<Mutex<Vec<(String, Value)>>>,
        server: Option<ControlServer>,
    }

    impl Harness {
        fn new(
            tag: &str,
            config: impl FnOnce(&mut ControlConfig),
            responder: impl Fn(String, Value) -> Result<Value, String> + Send + Sync + 'static,
        ) -> Self {
            let dir = TestDir::new(tag);
            let data = dir.0.join("data");
            fs::create_dir_all(&data).unwrap();
            let mut cfg = ControlConfig {
                runtime_root: Some(dir.0.clone()),
                poll_interval: Duration::from_millis(10),
                ..ControlConfig::default()
            };
            config(&mut cfg);
            let paths = runtime::endpoint_paths(&data, cfg.runtime_root.as_deref()).unwrap();
            let calls = Arc::new(Mutex::new(Vec::new()));
            let calls_clone = calls.clone();
            let dispatcher: Arc<dyn Dispatcher> = Arc::new(move |method: String, params: Value| {
                calls_clone
                    .lock()
                    .unwrap()
                    .push((method.clone(), params.clone()));
                responder(method, params)
            });
            let server = ControlServer::start(cfg, &data, dispatcher, || "running").unwrap();
            Self {
                dir,
                data,
                paths,
                calls,
                server: Some(server),
            }
        }

        fn grants_dir(&self) -> PathBuf {
            self.data.join("research").join("grants")
        }

        fn write_grant(&self, grant_id: &str, token: &str, study_id: &str, data_dir: &str) {
            let payload = json!({
                "grant_id": grant_id,
                "expires_at": u64::MAX,
                "token": token,
                "study_id": study_id,
                "data_dir": data_dir,
            });
            let path = if grant_id == protocol::INDICATOR_GRANT_ID {
                runtime::indicator_grant_path(&self.data)
            } else {
                self.grants_dir().join(format!("{grant_id}.json"))
            };
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, payload.to_string()).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        }

        fn discovery(&self) -> Option<Value> {
            let bytes = fs::read(&self.paths.endpoint_file).ok()?;
            serde_json::from_slice(&bytes).ok()
        }

        fn wait_listening(&self, expected: bool) {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                let listening = self
                    .discovery()
                    .and_then(|value| value["listening"].as_bool())
                    .unwrap_or(false);
                let socket_exists = Path::new(&self.paths.address).exists();
                if listening == expected && socket_exists == expected {
                    return;
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for listening={expected}"
                );
                thread::sleep(Duration::from_millis(10));
            }
        }

        fn raw_request(&self, line: &[u8]) -> Option<Value> {
            use std::io::{BufRead, BufReader, Write};
            use std::os::unix::net::UnixStream;
            let stream = UnixStream::connect(&self.paths.address).ok()?;
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut writer = stream.try_clone().unwrap();
            let mut reader = BufReader::new(stream);
            if writer.write_all(line).is_err() {
                return None;
            }
            if !line.ends_with(b"\n") {
                let _ = writer.write_all(b"\n");
            }
            let _ = writer.flush();
            let mut response = String::new();
            if reader.read_line(&mut response).ok()? == 0 {
                return None;
            }
            serde_json::from_str(&response).ok()
        }

        fn request(&self, grant_id: &str, token: &str, method: &str, params: Value) -> Value {
            let request_id = format!("req-{}", TEST_COUNTER.fetch_add(1, Ordering::SeqCst));
            let line = json!({
                "protocol_version": 1,
                "grant_id": grant_id,
                "token": token,
                "method": method,
                "request_id": request_id,
                "params": params,
            });
            let line = format!("{line}\n");
            self.raw_request(line.as_bytes()).expect("response")
        }
    }

    impl Drop for Harness {
        fn drop(&mut self) {
            if let Some(mut server) = self.server.take() {
                server.shutdown();
            }
        }
    }

    fn ok_responder() -> impl Fn(String, Value) -> Result<Value, String> + Send + Sync + 'static {
        |method: String, envelope: Value| {
            assert_eq!(method, "agent_request");
            Ok(json!({
                "protocol_version": 1,
                "request_id": envelope["request_id"],
                "ok": true,
                "result": {
                    "forwarded_method": envelope["method"],
                    "grant_id": envelope["grant_id"],
                    "params": envelope["params"],
                }
            }))
        }
    }

    #[test]
    fn listener_closes_when_last_grant_expires() {
        let harness = Harness::new("expiry", |_| {}, ok_responder());
        let data = harness.data.to_string_lossy().into_owned();
        harness.write_grant("grant_01", "secret", "study_1", &data);
        harness.wait_listening(true);
        let path = harness.grants_dir().join("grant_01.json");
        let mut grant: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        grant["expires_at"] = json!(1);
        fs::write(&path, grant.to_string()).unwrap();
        harness.wait_listening(false);
    }

    #[test]
    fn indicator_grant_is_scoped_to_indicator_methods() {
        let harness = Harness::new("indicator-scope", |_| {}, ok_responder());
        let data = harness.data.to_string_lossy().into_owned();
        harness.write_grant(
            protocol::INDICATOR_GRANT_ID,
            "indicator-secret",
            protocol::INDICATOR_STUDY_ID,
            &data,
        );
        harness.wait_listening(true);

        let ok = harness.request(
            protocol::INDICATOR_GRANT_ID,
            "indicator-secret",
            "indicator.import",
            json!({"path": "/tmp/example.json", "activate": true}),
        );
        assert_eq!(ok["ok"], true);
        assert_eq!(ok["result"]["forwarded_method"], "indicator.import");

        let wrong_scope = harness.request(
            protocol::INDICATOR_GRANT_ID,
            "indicator-secret",
            "capabilities",
            json!({}),
        );
        assert_eq!(wrong_scope["ok"], false);
        assert_eq!(wrong_scope["error"]["code"], codes::FORBIDDEN);

        harness.write_grant("grant_01", "secret", "study_1", &data);
        let wrong_scope = harness.request("grant_01", "secret", "indicator.import", json!({}));
        assert_eq!(wrong_scope["ok"], false);
        assert_eq!(wrong_scope["error"]["code"], codes::FORBIDDEN);

        let calls = harness.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "agent_request");
        assert_eq!(calls[0].1["method"], "indicator.import");
    }

    #[test]
    fn listener_tracks_grant_files_and_relays_agent_request() {
        let harness = Harness::new("lifecycle", |_| {}, ok_responder());
        let endpoint_path = harness.paths.endpoint_file.clone();
        let endpoint_meta = fs::symlink_metadata(&endpoint_path).unwrap();
        assert_eq!(endpoint_meta.permissions().mode() & 0o077, 0);
        assert_eq!(harness.discovery().unwrap()["listening"], false);
        assert!(!Path::new(&harness.paths.address).exists());

        let data = harness.data.to_string_lossy().into_owned();
        harness.write_grant("grant_01", "secret", "study_1", &data);
        harness.wait_listening(true);

        let discovery = harness.discovery().unwrap();
        assert_eq!(discovery["protocol_version"], 1);
        assert_eq!(
            discovery["data_dir"],
            runtime::canonical_data_dir(&harness.data)
                .to_string_lossy()
                .as_ref()
        );
        assert_eq!(discovery["endpoint"], harness.paths.address);
        assert_eq!(discovery["engine_status"], "running");
        assert_eq!(discovery["instance_id"].as_str().unwrap().len(), 32);
        use std::os::unix::fs::MetadataExt;
        let socket_meta = fs::symlink_metadata(&harness.paths.address).unwrap();
        assert_eq!(socket_meta.mode() & 0o077, 0);
        assert_eq!(socket_meta.uid(), runtime::current_uid());

        let response = harness.request("grant_01", "secret", "capabilities", json!({}));
        assert_eq!(response["ok"], true);
        assert_eq!(response["protocol_version"], 1);
        assert_eq!(response["result"]["forwarded_method"], "capabilities");
        assert_eq!(response["result"]["grant_id"], "grant_01");

        let calls = harness.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "agent_request");
        let envelope = &calls[0].1;
        assert_eq!(envelope["protocol_version"], 1);
        assert_eq!(envelope["grant_id"], "grant_01");
        assert_eq!(envelope["token"], "secret");
        assert_eq!(envelope["method"], "capabilities");
        assert_eq!(envelope["request_id"], response["request_id"]);
        assert_eq!(envelope["params"], json!({}));
        drop(calls);

        fs::remove_file(harness.grants_dir().join("grant_01.json")).unwrap();
        harness.wait_listening(false);
        let line = format!(
            "{}\n",
            json!({
                "protocol_version": 1,
                "grant_id": "grant_01",
                "token": "secret",
                "method": "capabilities",
                "request_id": "req-after",
                "params": {},
            })
        );
        assert!(harness.raw_request(line.as_bytes()).is_none());
    }

    #[test]
    fn rejects_unlisted_methods_without_dispatch() {
        let harness = Harness::new("whitelist", |_| {}, ok_responder());
        let data = harness.data.to_string_lossy().into_owned();
        harness.write_grant("grant_01", "secret", "study_1", &data);
        harness.wait_listening(true);

        let response = harness.request("grant_01", "secret", "model_enable", json!({}));
        assert_eq!(response["ok"], false);
        assert_eq!(response["error"]["code"], codes::FORBIDDEN);
        for forbidden in [
            "agent_request",
            "model_report",
            "delete_data",
            "model.activate",
            "study.create",
        ] {
            let response = harness.request("grant_01", "secret", forbidden, json!({}));
            assert_eq!(response["error"]["code"], codes::FORBIDDEN, "{forbidden}");
        }
        assert!(harness.calls.lock().unwrap().is_empty());
    }

    #[test]
    fn rejects_bad_grants_tokens_scope_and_structure() {
        let harness = Harness::new("auth", |_| {}, ok_responder());
        let data = harness.data.to_string_lossy().into_owned();
        harness.write_grant("grant_01", "secret", "study_1", &data);
        harness.wait_listening(true);

        let wrong_token = harness.request("grant_01", "other", "capabilities", json!({}));
        assert_eq!(wrong_token["error"]["code"], codes::UNAUTHORIZED);
        let missing_grant = harness.request("grant_missing", "secret", "capabilities", json!({}));
        assert_eq!(missing_grant["error"]["code"], codes::UNAUTHORIZED);
        let malformed = harness.raw_request(b"not json\n").unwrap();
        assert_eq!(malformed["error"]["code"], codes::INVALID_REQUEST);
        assert!(malformed["request_id"].is_null());
        let bad_version = harness
            .raw_request(
                json!({
                    "protocol_version": 2,
                    "grant_id": "grant_01",
                    "token": "secret",
                    "method": "capabilities",
                    "request_id": "v2",
                    "params": {},
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap();
        assert_eq!(bad_version["error"]["code"], codes::INVALID_REQUEST);
        assert_eq!(bad_version["request_id"], "v2");
        let traversal = harness.request("../grant_01", "secret", "capabilities", json!({}));
        assert_eq!(traversal["error"]["code"], codes::INVALID_REQUEST);
        let bad_params = harness
            .raw_request(
                json!({
                    "protocol_version": 1,
                    "grant_id": "grant_01",
                    "token": "secret",
                    "method": "experiment.list",
                    "request_id": "p1",
                    "params": {"limit": 0},
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap();
        assert_eq!(bad_params["error"]["code"], codes::INVALID_REQUEST);
        let too_many = harness
            .raw_request(
                json!({
                    "protocol_version": 1,
                    "grant_id": "grant_01",
                    "token": "secret",
                    "method": "experiment.list",
                    "request_id": "p2",
                    "params": {"limit": protocol::MAX_PAGE_LIMIT + 1},
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap();
        assert_eq!(too_many["error"]["code"], codes::INVALID_REQUEST);

        let other_data = harness.dir.0.join("other-data");
        fs::create_dir_all(&other_data).unwrap();
        harness.write_grant(
            "grant_02",
            "secret2",
            "study_2",
            other_data.to_string_lossy().as_ref(),
        );
        let wrong_scope = harness.request("grant_02", "secret2", "capabilities", json!({}));
        assert_eq!(wrong_scope["error"]["code"], codes::UNAUTHORIZED);
        assert!(harness.calls.lock().unwrap().is_empty());
    }

    #[test]
    fn enforces_request_size_and_read_rate_limits() {
        let harness = Harness::new(
            "limits",
            |config| {
                config.max_request_bytes = 300;
                config.read_burst = 1;
                config.read_requests_per_second = 0.0;
            },
            ok_responder(),
        );
        let data = harness.data.to_string_lossy().into_owned();
        harness.write_grant("grant_01", "secret", "study_1", &data);
        harness.wait_listening(true);

        let first = harness.request("grant_01", "secret", "capabilities", json!({}));
        assert_eq!(first["ok"], true);
        let second = harness.request(
            "grant_01",
            "secret",
            "study.get",
            json!({"study_id": "study_1"}),
        );
        assert_eq!(second["error"]["code"], codes::RATE_LIMITED);

        let oversized = format!(
            "{}\n",
            json!({
                "protocol_version": 1,
                "grant_id": "grant_01",
                "token": "secret",
                "method": "experiment.submit",
                "request_id": "big",
                "params": {"blob": "x".repeat(1000)},
            })
        );
        let response = harness.raw_request(oversized.as_bytes()).unwrap();
        assert_eq!(response["error"]["code"], codes::REQUEST_TOO_LARGE);
        assert!(response["request_id"].is_null());
    }

    #[test]
    fn maps_engine_errors_and_preserves_business_responses() {
        let mode = Arc::new(AtomicUsize::new(0));
        let mode_clone = mode.clone();
        let harness = Harness::new(
            "responses",
            |_| {},
            move |_method, envelope| match mode_clone.load(Ordering::SeqCst) {
                0 => Ok(json!({
                    "protocol_version": 1,
                    "request_id": envelope["request_id"],
                    "ok": false,
                    "error": {"code": "quota_exceeded", "message": "研究额度已用尽"}
                })),
                1 => Err("请求过多，请稍后重试".into()),
                2 => Err("请求超时，请检查当前状态".into()),
                3 => Err("行情服务已断开，正在重新连接".into()),
                _ => Ok(json!({
                    "protocol_version": 1,
                    "request_id": "wrong",
                    "ok": true,
                    "result": {}
                })),
            },
        );
        let data = harness.data.to_string_lossy().into_owned();
        harness.write_grant("grant_01", "secret", "study_1", &data);
        harness.wait_listening(true);

        let business = harness.request(
            "grant_01",
            "secret",
            "experiment.report",
            json!({"run_id": "run_1"}),
        );
        assert_eq!(business["ok"], false);
        assert_eq!(business["error"]["code"], "quota_exceeded");
        assert_eq!(business["error"]["message"], "研究额度已用尽");

        mode.store(1, Ordering::SeqCst);
        let queue = harness.request("grant_01", "secret", "experiment.submit", json!({}));
        assert_eq!(queue["error"]["code"], codes::QUEUE_FULL);

        mode.store(2, Ordering::SeqCst);
        let timeout = harness.request("grant_01", "secret", "experiment.submit", json!({}));
        assert_eq!(timeout["error"]["code"], codes::TIMEOUT);

        mode.store(3, Ordering::SeqCst);
        let unavailable = harness.request("grant_01", "secret", "experiment.submit", json!({}));
        assert_eq!(unavailable["error"]["code"], codes::ENGINE_UNAVAILABLE);

        mode.store(4, Ordering::SeqCst);
        let invalid = harness.request("grant_01", "secret", "experiment.submit", json!({}));
        assert_eq!(invalid["error"]["code"], codes::ENGINE_UNAVAILABLE);
    }

    #[test]
    fn removes_stale_socket_before_listening() {
        use std::os::unix::net::UnixListener;
        let dir = TestDir::new("stale");
        let data = dir.0.join("data");
        fs::create_dir_all(&data).unwrap();
        let config = ControlConfig {
            runtime_root: Some(dir.0.clone()),
            ..ControlConfig::default()
        };
        let paths = runtime::endpoint_paths(&data, config.runtime_root.as_deref()).unwrap();
        runtime::ensure_runtime_dir(&paths, config.runtime_root.as_deref()).unwrap();
        let stale = UnixListener::bind(&paths.address).unwrap();
        drop(stale);
        assert!(Path::new(&paths.address).exists());

        let dispatcher: Arc<dyn Dispatcher> = Arc::new(ok_responder());
        let mut server = ControlServer::start(config, &data, dispatcher, || "running").unwrap();
        fs::create_dir_all(data.join("research").join("grants")).unwrap();
        fs::write(
            data.join("research/grants/grant_01.json"),
            json!({
                "grant_id": "grant_01",
                "token": "secret",
                "study_id": "study_1",
                "data_dir": data.to_string_lossy(),
                "expires_at": u64::MAX,
            })
            .to_string(),
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if Path::new(&paths.address).exists() {
                if let Ok(stream) = std::os::unix::net::UnixStream::connect(&paths.address) {
                    drop(stream);
                    break;
                }
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(10));
        }
        server.shutdown();
    }
}
