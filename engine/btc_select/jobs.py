"""Run CPU training in a separate, pausable process. Only progress uses stdout."""

import asyncio
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import psutil


def now_ms():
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

    job = win32job.CreateJobObject(None, None)
    limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
    process = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, pid)
    win32job.AssignProcessToJobObject(job, process)
    return job


def worker(output, parent, symbol, strategy, trials, threads):
    stream = protocol_stream()
    # PR_SET_PDEATHSIG also stops orphaned workers paused with SIGSTOP.
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
        if os.getppid() != int(parent):
            return 1
    process = psutil.Process()
    if sys.platform == "win32":
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:
        os.nice(10)
    process.cpu_affinity(sorted(process.cpu_affinity())[-int(threads) :])

    def progress(value, message):
        print(
            json.dumps(dict(progress=round(value * 100, 2), message=message)),
            file=stream,
        )

    try:
        from .history import History
        from .training import train

        directory = Path(output)
        frame = History(directory.parents[1] / "data", None).read(symbol)
        train(frame, symbol, strategy, directory, int(trials), int(threads), progress)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        progress(0, str(exc) or type(exc).__name__)
        return 1
    return 0


class Jobs:
    def __init__(self, root, store, changed):
        self.root = root
        self.store = store
        self.changed = changed
        self.state = {}
        self.processes = {}
        self.windows_groups = {}
        self.tasks = {}
        self.manual = set()
        self.suspended = set()
        self.pressure = False
        self.slots = asyncio.Semaphore(2)

    def start(self, symbol, strategy, trials, threads):
        if symbol in self.tasks:
            raise ValueError("该合约已有训练任务")
        if not 1 <= trials <= 1000 or threads < 1:
            raise ValueError("请检查试验次数与线程数")
        threads = min(threads, max(1, len(psutil.Process().cpu_affinity()) - 1))
        job = dict(
            status="running",
            progress=0,
            message=f"等待训练资源，最多 {threads} 个 CPU 线程",
        )
        self.state["train:" + symbol] = job
        self.tasks[symbol] = asyncio.create_task(self.run(symbol, strategy, trials, threads, job))
        self.changed("jobs")

    def pause(self, symbol, paused):
        if symbol not in self.tasks:
            raise ValueError("找不到训练任务")
        if paused:
            self.manual.add(symbol)
        else:
            self.manual.discard(symbol)
        self.apply_pause(symbol)

    def apply_pause(self, symbol):
        stop = symbol in self.manual or self.pressure
        proc = self.processes.get(symbol)
        if proc and proc.returncode is None and stop != (symbol in self.suspended):
            try:
                process = psutil.Process(proc.pid)
                if stop:
                    process.suspend()
                    self.suspended.add(symbol)
                else:
                    process.resume()
                    self.suspended.discard(symbol)
            except psutil.NoSuchProcess:
                self.suspended.discard(symbol)
        job = self.state["train:" + symbol]
        status = "paused" if stop else "running"
        message = "手动暂停" if symbol in self.manual else "系统资源紧张，自动暂停" if stop else "继续训练"
        if job.get("status") != status or job.get("message") != message:
            job.update(status=status, message=message)
            self.changed("jobs")

    def throttle(self):
        cpu, mem = psutil.cpu_percent(), psutil.virtual_memory().percent
        pause = (cpu > 96 or mem > 92) or (self.pressure and (cpu > 85 or mem > 88))
        if self.pressure != pause:
            self.pressure = pause
            for symbol in self.tasks:
                self.apply_pause(symbol)

    async def run(self, symbol, name, trials, threads, job):
        version = f"{symbol}-{now_ms()}-{uuid4().hex[:6]}"
        output = self.root / "models" / version
        try:
            output.mkdir(parents=True)
            strategy = name
            if name != "Baseline":
                strategy = str(output / "strategy.py")
                shutil.copyfile(self.root / "strategies" / (name + ".py"), strategy)
            async with self.slots:
                while symbol in self.manual or self.pressure:
                    self.apply_pause(symbol)
                    await asyncio.sleep(0.25)
                job.update(message=f"初始化 FreqAI · {threads} 线程")
                self.changed("jobs")
                env = {
                    **os.environ,
                    "OMP_NUM_THREADS": str(threads),
                    "OPENBLAS_NUM_THREADS": "1",
                    "POLARS_MAX_THREADS": str(threads),
                    "RAYON_NUM_THREADS": str(threads),
                }
                with (output / "train.log").open("w", encoding="utf-8") as log:
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "btc_select.jobs",
                        str(output),
                        str(os.getpid()),
                        symbol,
                        strategy,
                        str(trials),
                        str(threads),
                        env=env,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=log,
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                    )
                    self.processes[symbol] = proc
                    if sys.platform == "win32":
                        self.windows_groups[symbol] = windows_worker_group(proc.pid)
                    if self.pressure or symbol in self.manual:
                        self.apply_pause(symbol)
                    async for line in proc.stdout:
                        msg = json.loads(line)
                        job.update(msg)
                        self.changed("jobs")
                        print(msg["message"], file=log, flush=True)
                    if await proc.wait():
                        raise RuntimeError(job["message"] + " · 详见 " + str(output / "train.log"))
                report = json.loads((output / "report.json").read_text(encoding="utf-8"))
                self.store.add_model(symbol, name, version, now_ms(), report)
                self.changed("models")
                job.update(
                    status="done",
                    progress=100,
                    message="报告已生成，请查看各方向的验收结果",
                )
        except Exception as exc:
            job.update(status="error", message=str(exc))
        finally:
            self.changed("jobs")
            proc = self.processes.pop(symbol, None)
            if proc and proc.returncode is None:
                proc.kill()
                await proc.wait()
            self.manual.discard(symbol)
            self.suspended.discard(symbol)
            self.windows_groups.pop(symbol, None)
            self.tasks.pop(symbol, None)


if __name__ == "__main__":
    sys.exit(worker(*sys.argv[1:]))
