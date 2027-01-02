"""Process-level runtime helpers: millisecond clock, protocol stream, and Windows job objects."""

import os
import time


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def protocol_stream():
    # Native libraries and third-party strategies can write directly to fd 1.
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    return stream


def windows_worker_group(pid):
    """The engine holds the only job handle, so even a suspended worker dies with it."""
    import win32api
    import win32con
    import win32job

    job = win32job.CreateJobObject(None, "")
    limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
    process = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, pid)
    win32job.AssignProcessToJobObject(job, process)
    return job
