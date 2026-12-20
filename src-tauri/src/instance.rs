//! OS-held exclusive lock that prevents two desktop engines from writing to
//! the same data directory. Different data directories remain independent.
use std::{
    fs::{File, OpenOptions},
    path::{Path, PathBuf},
};

pub const LOCK_FILE: &str = ".instance.lock";

pub struct InstanceLock {
    _file: File,
    path: PathBuf,
}

impl InstanceLock {
    /// Acquires an exclusive non-blocking lock on `<data>/.instance.lock`.
    /// The file handle is kept open for the lifetime of the instance.
    pub fn acquire(data_dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(data_dir)
            .map_err(|_| format!("无法创建数据目录：{}", data_dir.display()))?;
        let path = data_dir.join(LOCK_FILE);
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options
            .open(&path)
            .map_err(|_| format!("无法打开实例锁文件：{}", path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
        }
        let lock = Self { _file: file, path };
        lock.try_lock()?;
        Ok(lock)
    }

    #[cfg(unix)]
    fn try_lock(&self) -> Result<(), String> {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn flock(fd: i32, operation: i32) -> i32;
        }
        const LOCK_EX: i32 = 2;
        const LOCK_NB: i32 = 4;
        // SAFETY: the descriptor belongs to the open File held by `self`.
        let result = unsafe { flock(self._file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if result == 0 {
            Ok(())
        } else {
            Err(format!(
                "数据目录已被另一个 BTC Select 实例占用：{}",
                self.path.display()
            ))
        }
    }

    #[cfg(windows)]
    fn try_lock(&self) -> Result<(), String> {
        use std::{ffi::c_void, os::windows::io::AsRawHandle};
        #[repr(C)]
        struct Overlapped {
            internal: usize,
            internal_high: usize,
            offset: u32,
            offset_high: u32,
            event: *mut c_void,
        }
        type Handle = *mut c_void;
        const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
        const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
        #[link(name = "kernel32")]
        extern "system" {
            fn LockFileEx(
                file: Handle,
                flags: u32,
                reserved: u32,
                bytes_low: u32,
                bytes_high: u32,
                overlapped: *mut Overlapped,
            ) -> i32;
        }
        let mut overlapped = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            event: std::ptr::null_mut(),
        };
        // SAFETY: handle is valid for `self._file`; overlapped is a valid
        // zeroed OVERLAPPED struct for the duration of the call.
        let result = unsafe {
            LockFileEx(
                self._file.as_raw_handle() as Handle,
                LOCKFILE_FAIL_IMMEDIATELY | LOCKFILE_EXCLUSIVE_LOCK,
                0,
                1,
                0,
                &mut overlapped,
            )
        };
        if result != 0 {
            Ok(())
        } else {
            Err(format!(
                "数据目录已被另一个 BTC Select 实例占用：{}",
                self.path.display()
            ))
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn try_lock(&self) -> Result<(), String> {
        Err("当前平台不支持实例独占锁".into())
    }
}

impl Drop for InstanceLock {
    #[cfg(unix)]
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn flock(fd: i32, operation: i32) -> i32;
        }
        const LOCK_UN: i32 = 8;
        // SAFETY: unlock on the still-open descriptor; closing also releases it.
        unsafe {
            flock(self._file.as_raw_fd(), LOCK_UN);
        }
    }

    #[cfg(windows)]
    fn drop(&mut self) {
        use std::{ffi::c_void, os::windows::io::AsRawHandle};
        #[repr(C)]
        struct Overlapped {
            internal: usize,
            internal_high: usize,
            offset: u32,
            offset_high: u32,
            event: *mut c_void,
        }
        type Handle = *mut c_void;
        #[link(name = "kernel32")]
        extern "system" {
            fn UnlockFileEx(
                file: Handle,
                reserved: u32,
                bytes_low: u32,
                bytes_high: u32,
                overlapped: *mut Overlapped,
            ) -> i32;
        }
        let mut overlapped = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            event: std::ptr::null_mut(),
        };
        // SAFETY: matches the 1-byte lock acquired in try_lock.
        unsafe {
            UnlockFileEx(
                self._file.as_raw_handle() as Handle,
                0,
                1,
                0,
                &mut overlapped,
            );
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn drop(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "btc-select-lock-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn same_directory_is_exclusive_and_other_directories_are_independent() {
        let first = temp_dir("a");
        let second = temp_dir("b");
        let lock = InstanceLock::acquire(&first).unwrap();
        assert!(InstanceLock::acquire(&first).is_err());
        let other = InstanceLock::acquire(&second).unwrap();
        drop(lock);
        let reacquired = InstanceLock::acquire(&first).unwrap();
        drop(reacquired);
        drop(other);
        let _ = std::fs::remove_dir_all(&first);
        let _ = std::fs::remove_dir_all(&second);
    }
}
