//! Lightweight rotating file logger under `<data_dir>/logs/`.
//!
//! Writes `desktop.log` (Rust shell, IPC errors, engine lifecycle, panics) and
//! `engine.log` (captured Python engine stderr and tracebacks) with zero extra
//! crate dependencies. Never logs grant tokens or quote payloads.

use serde_json::{json, Value};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::{SystemTime, UNIX_EPOCH},
};

pub const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;
pub const MAX_LOG_BACKUPS: usize = 2;
const MAX_TAIL_READ_BYTES: u64 = 256 * 1024;
const DEFAULT_TAIL_LINES: usize = 200;
const MAX_TAIL_LINES: usize = 1000;

struct RotatingWriter {
    path: PathBuf,
    max_bytes: u64,
    max_backups: usize,
}

impl RotatingWriter {
    fn new(path: PathBuf, max_bytes: u64, max_backups: usize) -> Self {
        Self {
            path,
            max_bytes,
            max_backups,
        }
    }

    fn backup_path(&self, index: usize) -> PathBuf {
        PathBuf::from(format!("{}.{index}", self.path.display()))
    }

    fn rotate_if_needed(&self, incoming_len: u64) {
        let current_len = fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        if current_len == 0 || current_len.saturating_add(incoming_len) <= self.max_bytes {
            return;
        }
        let oldest = self.backup_path(self.max_backups);
        let _ = fs::remove_file(&oldest);
        for index in (1..self.max_backups).rev() {
            let from = self.backup_path(index);
            let to = self.backup_path(index + 1);
            if from.exists() {
                let _ = fs::rename(&from, &to);
            }
        }
        if self.path.exists() {
            let _ = fs::rename(&self.path, self.backup_path(1));
        }
    }

    fn append_line(&self, line: &str) {
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        let data_len = (trimmed.len() + 1) as u64;
        self.rotate_if_needed(data_len);
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = file.write_all(trimmed.as_bytes());
            let _ = file.write_all(b"\n");
        }
    }

    fn clear(&self) -> Result<(), String> {
        if self.path.exists() {
            OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&self.path)
                .map_err(|e| format!("无法清空日志文件: {e}"))?;
        }
        for index in 1..=self.max_backups {
            let backup = self.backup_path(index);
            if backup.exists() {
                let _ = fs::remove_file(&backup);
            }
        }
        Ok(())
    }
}

pub struct Logger {
    dir: PathBuf,
    desktop: Mutex<RotatingWriter>,
    engine: Mutex<RotatingWriter>,
}

static GLOBAL_LOGGER: OnceLock<Logger> = OnceLock::new();

impl Logger {
    pub fn new(data_dir: &Path) -> Self {
        let dir = data_dir.join("logs");
        let _ = fs::create_dir_all(&dir);
        Self {
            desktop: Mutex::new(RotatingWriter::new(
                dir.join("desktop.log"),
                MAX_LOG_BYTES,
                MAX_LOG_BACKUPS,
            )),
            engine: Mutex::new(RotatingWriter::new(
                dir.join("engine.log"),
                MAX_LOG_BYTES,
                MAX_LOG_BACKUPS,
            )),
            dir,
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn write(&self, level: &str, scope: &str, message: &str) {
        let stamp = format_utc_now();
        let line = format!("[{stamp}] [{level}] [{scope}] {message}");
        if let Ok(writer) = self.desktop.lock() {
            writer.append_line(&line);
        }
        if matches!(level, "WARN" | "ERROR") {
            eprintln!("{line}");
        }
    }

    pub fn write_engine_line(&self, raw: &str) {
        let stamp = format_utc_now();
        let cleaned = raw.trim_end_matches(['\r', '\n']);
        if cleaned.is_empty() {
            return;
        }
        let line = format!("[{stamp}] {cleaned}");
        if let Ok(writer) = self.engine.lock() {
            writer.append_line(&line);
        }
    }

    fn path_for(&self, name: &str) -> Result<PathBuf, String> {
        match name {
            "desktop" => Ok(self.dir.join("desktop.log")),
            "engine" => Ok(self.dir.join("engine.log")),
            _ => Err("未知的日志名称，仅支持 desktop 或 engine".into()),
        }
    }

    pub fn info_json(&self) -> Value {
        let files: Vec<Value> = ["desktop", "engine"]
            .iter()
            .map(|name| {
                let path = self.dir.join(format!("{name}.log"));
                let meta = fs::metadata(&path).ok();
                let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                let modified = meta
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_millis() as u64);
                json!({
                    "name": name,
                    "filename": format!("{name}.log"),
                    "path": path.to_string_lossy(),
                    "size": size,
                    "modified": modified,
                })
            })
            .collect();
        json!({
            "dir": self.dir.to_string_lossy(),
            "files": files,
        })
    }

    pub fn read_tail_json(&self, name: &str, lines: Option<usize>) -> Result<Value, String> {
        let path = self.path_for(name)?;
        let limit = lines.unwrap_or(DEFAULT_TAIL_LINES).clamp(1, MAX_TAIL_LINES);
        if !path.is_file() {
            return Ok(json!({
                "name": name,
                "filename": format!("{name}.log"),
                "path": path.to_string_lossy(),
                "size": 0,
                "content": "",
            }));
        }
        let content = read_file_tail(&path, limit).map_err(|e| format!("无法读取日志: {e}"))?;
        let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        Ok(json!({
            "name": name,
            "filename": format!("{name}.log"),
            "path": path.to_string_lossy(),
            "size": size,
            "content": content,
        }))
    }

    pub fn clear(&self, name: &str) -> Result<(), String> {
        match name {
            "desktop" => self
                .desktop
                .lock()
                .map_err(|_| "日志锁不可用".to_owned())?
                .clear(),
            "engine" => self
                .engine
                .lock()
                .map_err(|_| "日志锁不可用".to_owned())?
                .clear(),
            _ => Err("未知的日志名称，仅支持 desktop 或 engine".into()),
        }
    }
}

pub fn init(data_dir: &Path) -> &'static Logger {
    GLOBAL_LOGGER.get_or_init(|| Logger::new(data_dir))
}

pub fn global() -> Option<&'static Logger> {
    GLOBAL_LOGGER.get()
}

pub fn log(level: &str, scope: &str, message: impl AsRef<str>) {
    if let Some(logger) = global() {
        logger.write(level, scope, message.as_ref());
    } else if matches!(level, "WARN" | "ERROR") {
        eprintln!("[{level}] [{scope}] {}", message.as_ref());
    }
}

pub fn info(scope: &str, message: impl AsRef<str>) {
    log("INFO", scope, message);
}

pub fn warn(scope: &str, message: impl AsRef<str>) {
    log("WARN", scope, message);
}

pub fn error(scope: &str, message: impl AsRef<str>) {
    log("ERROR", scope, message);
}

pub fn engine_stderr_line(line: &str) {
    if let Some(logger) = global() {
        logger.write_engine_line(line);
    }
}

pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}", l.file(), l.line()))
            .unwrap_or_else(|| "unknown".into());
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_owned()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "panic".into()
        };
        error("panic", format!("{msg} @ {location}"));
        previous(info);
    }));
}

fn read_file_tail(path: &Path, max_lines: usize) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let len = file.metadata()?.len();
    let start = len.saturating_sub(MAX_TAIL_READ_BYTES);
    file.seek(SeekFrom::Start(start))?;
    let mut buf = Vec::with_capacity((len - start) as usize);
    file.read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<&str> = text.lines().collect();
    if start > 0 && !lines.is_empty() {
        // Drop potentially partial first line when seeking mid-file.
        lines.remove(0);
    }
    if lines.len() > max_lines {
        let skip = lines.len() - max_lines;
        lines.drain(0..skip);
    }
    Ok(lines.join("\n"))
}

fn format_utc_now() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    format_utc_timestamp(secs, millis)
}

fn format_utc_timestamp(secs: i64, millis: u32) -> String {
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

// Howard Hinnant's civil_from_days algorithm (UTC proleptic Gregorian calendar).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn formats_utc_timestamps_accurately() {
        assert_eq!(format_utc_timestamp(0, 5), "1970-01-01 00:00:00.005Z");
        assert_eq!(
            format_utc_timestamp(1_766_404_800, 123),
            "2025-12-22 12:00:00.123Z"
        );
    }

    #[test]
    fn rotates_tails_and_clears_logs() {
        let dir = std::env::temp_dir().join(format!(
            "btc-select-logger-test-{}-{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let path = dir.join("desktop.log");
        let writer = RotatingWriter::new(path.clone(), 40, 2);
        writer.append_line("first line is twenty-five bytes");
        writer.append_line("second line triggers rotation!!");
        writer.append_line("third line triggers backup 2!!!");
        assert!(path.is_file());
        assert!(writer.backup_path(1).is_file());
        assert!(writer.backup_path(2).is_file());

        let tail = read_file_tail(&path, 5).unwrap();
        assert_eq!(tail, "third line triggers backup 2!!!");

        writer.clear().unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), 0);
        assert!(!writer.backup_path(1).exists());
        assert!(!writer.backup_path(2).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn logger_separates_desktop_and_engine_streams() {
        let dir = std::env::temp_dir().join(format!(
            "btc-select-logger-streams-{}-{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let logger = Logger::new(&dir);
        logger.write("INFO", "app", "started");
        logger.write_engine_line("[ERROR] [btc_select] boom");
        let desk = logger.read_tail_json("desktop", Some(10)).unwrap();
        let eng = logger.read_tail_json("engine", Some(10)).unwrap();
        assert!(desk["content"].as_str().unwrap().contains("started"));
        assert!(eng["content"].as_str().unwrap().contains("boom"));
        assert!(logger.read_tail_json("other", Some(10)).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
