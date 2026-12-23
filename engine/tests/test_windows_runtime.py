"""Windows job objects must also terminate a suspended training process."""

import queue
import subprocess
import sys
import threading

import psutil
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows-only job object")


def test_job_kills_suspended_worker_when_engine_exits():
    code = """
import os, subprocess, sys, time
from btc_select.runtime.jobs import windows_worker_group
worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],
                          creationflags=subprocess.CREATE_NO_WINDOW)
try:
    job = windows_worker_group(worker.pid)
except BaseException:
    worker.kill()
    worker.wait()
    raise
print(os.getpid(), worker.pid, flush=True)
time.sleep(120)
"""
    owner = subprocess.Popen(
        [sys.executable, "-u", "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    output = queue.Queue()
    threading.Thread(target=lambda: output.put(owner.stdout.readline()), daemon=True).start()
    worker = None
    try:
        line = output.get(timeout=30)
        if not line:
            raise AssertionError(owner.stderr.read())
        owner_pid, worker_pid = map(int, line.split())
        worker = psutil.Process(worker_pid)
        worker.suspend()
        # A venv launcher may have a different PID from the Python job owner.
        psutil.Process(owner_pid).kill()
        owner.wait(timeout=10)
        worker.wait(timeout=10)
        assert not worker.is_running()
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=10)
        if worker is not None and worker.is_running():
            worker.kill()
            worker.wait(timeout=10)
