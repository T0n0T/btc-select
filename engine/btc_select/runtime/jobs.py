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

from .. import BUILTIN_STRATEGIES
from .resources import TrainingResources
from ..ml.validation import DEFAULT_HISTORY_DAYS, validate_history_days


CHECKPOINT_FILENAME = "checkpoint.json"
REPORT_FILENAME = "report.json"


def now_ms():
    return time.time_ns() // 1_000_000


def _write_checkpoint(output: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = output / (CHECKPOINT_FILENAME + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, output / CHECKPOINT_FILENAME)


def _read_checkpoint(output: Path) -> dict | None:
    path = output / CHECKPOINT_FILENAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _interrupted_job_state(cp: dict, *, status: str = "interrupted", error_message: str | None = None) -> dict:
    raw_msg = str(cp.get("message") or "").strip()
    if status == "error":
        message = error_message or raw_msg or "训练异常，可断点续训"
    else:
        detail = f"（{raw_msg}）" if raw_msg else ""
        message = f"上次训练已中断{detail}，可断点续训"
    return dict(
        status=status,
        progress=float(cp.get("progress") or 0),
        message=message,
        version=str(cp["version"]),
        strategy=str(cp["strategy"]),
        trials=int(cp["trials"]),
        history_days=cp.get("history_days", "full"),
        threads=int(cp.get("threads") or 1),
        stage=str(cp.get("stage") or "init"),
        resumable=True,
    )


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

    last_value = 0.0

    def progress(value, message):
        nonlocal last_value
        last_value = float(value)
        print(
            json.dumps(dict(progress=round(last_value * 100, 2), message=message)),
            file=stream,
        )

    try:
        from .history import History
        from ..ml.training import train

        directory = Path(output)
        frame = History(directory.parents[1] / "data", None).read(symbol)
        cp = _read_checkpoint(directory)
        days = cp.get("history_days", "full") if cp is not None else DEFAULT_HISTORY_DAYS
        train_cfg = cp.get("config") if cp is not None and isinstance(cp.get("config"), dict) else None
        if train_cfg is not None:
            resources = train_cfg.get("resources") if isinstance(train_cfg.get("resources"), dict) else {}
            train_cfg = {
                **train_cfg,
                "strategy": strategy,
                "resources": {**resources, "threads": int(threads)},
            }
        train(
            frame,
            symbol,
            strategy,
            directory,
            int(trials),
            int(threads),
            progress,
            config=train_cfg,
            history_days=days,
        )
    except Exception as exc:
        import traceback

        traceback.print_exc()
        progress(last_value, str(exc) or type(exc).__name__)
        return 1
    return 0


class Jobs:
    def __init__(self, root, store, changed):
        self.root = root
        self.store = store
        self.changed = changed
        self.state = {}
        self.interrupted = {}
        self.processes = {}
        self.windows_groups = {}
        self.tasks = {}
        self.manual = set()
        self.suspended = set()
        self.cancel_requests = {}
        self.pressure = False
        self.resources = TrainingResources()
        self.slots = self.resources.slots
        self._scan_interrupted()

    def _scan_interrupted(self):
        models_dir = self.root / "models"
        if not models_dir.is_dir():
            return
        latest: dict[str, tuple[float, dict]] = {}
        for cp_path in models_dir.glob(f"*/{CHECKPOINT_FILENAME}"):
            model_dir = cp_path.parent
            if (model_dir / REPORT_FILENAME).is_file():
                try:
                    cp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            cp = _read_checkpoint(model_dir)
            if not cp or cp.get("stage") == "done":
                continue
            symbol = str(cp.get("symbol") or "").strip()
            strategy = str(cp.get("strategy") or "").strip()
            trials = cp.get("trials")
            if not symbol or not strategy or not isinstance(trials, (int, float)) or int(trials) < 1:
                continue
            if strategy not in BUILTIN_STRATEGIES and not (model_dir / "strategy.py").is_file():
                continue
            cp["version"] = model_dir.name
            cp["trials"] = int(trials)
            try:
                stamp = float(cp.get("updated") or cp.get("created") or cp_path.stat().st_mtime * 1000)
            except OSError:
                stamp = 0.0
            prev = latest.get(symbol)
            if prev is None or stamp > prev[0]:
                latest[symbol] = (stamp, cp)
        for symbol, (_, cp) in latest.items():
            self.interrupted[symbol] = cp
            self.state["train:" + symbol] = _interrupted_job_state(cp)

    def _discard_interrupted_dir(self, symbol: str) -> bool:
        cp = self.interrupted.pop(symbol, None)
        if not cp:
            return False
        version = str(cp.get("version") or "")
        if version:
            target = self.root / "models" / version
            if target.is_dir() and not (target / REPORT_FILENAME).is_file():
                shutil.rmtree(target, ignore_errors=True)
        return True

    def start(self, symbol, strategy, trials, threads, *, history_days=DEFAULT_HISTORY_DAYS, config=None):
        validate_history_days(history_days)
        if symbol in self.tasks:
            raise ValueError("该合约已有训练任务")
        if not 1 <= trials <= 1000 or threads < 1:
            raise ValueError("请检查试验次数与线程数")
        threads = min(threads, max(1, len(psutil.Process().cpu_affinity()) - 1))
        self._discard_interrupted_dir(symbol)
        version = f"{symbol}-{now_ms()}-{uuid4().hex[:6]}"
        output = self.root / "models" / version
        output.mkdir(parents=True)
        if strategy not in BUILTIN_STRATEGIES:
            shutil.copyfile(self.root / "strategies" / (strategy + ".py"), output / "strategy.py")
        created = now_ms()
        init_msg = f"等待训练资源，最多 {threads} 个 CPU 线程"
        cp_payload = dict(
            schema_version=1,
            version=version,
            symbol=symbol,
            strategy=strategy,
            trials=int(trials),
            history_days=history_days,
            threads=int(threads),
            created=created,
            updated=created,
            stage="init",
            progress=0,
            message=init_msg,
        )
        if config is not None:
            cp_payload["config"] = config
        _write_checkpoint(output, cp_payload)
        job = dict(
            status="running",
            progress=0,
            message=init_msg,
            version=version,
            strategy=strategy,
            trials=int(trials),
            history_days=history_days,
            threads=int(threads),
            stage="init",
            resumable=False,
        )
        self.state["train:" + symbol] = job
        self.tasks[symbol] = asyncio.create_task(
            self.run(symbol, strategy, version, trials, threads, job, resume=False)
        )
        self.changed("jobs")

    def resume_interrupted(self, symbol, threads=None):
        if symbol in self.tasks:
            raise ValueError("该合约已有训练任务")
        cp = self.interrupted.get(symbol)
        if not cp:
            raise ValueError("找不到可续训的断点任务")
        version = str(cp["version"])
        output = self.root / "models" / version
        if not (output / CHECKPOINT_FILENAME).is_file() or (output / REPORT_FILENAME).is_file():
            self.interrupted.pop(symbol, None)
            self.state.pop("train:" + symbol, None)
            self.changed("jobs")
            raise ValueError("断点文件已失效，请重新发起训练")
        strategy = str(cp["strategy"])
        if strategy not in BUILTIN_STRATEGIES and not (output / "strategy.py").is_file():
            raise ValueError("断点对应的策略文件缺失，请放弃断点后重新训练")
        trials = int(cp["trials"])
        req_threads = int(cp.get("threads") or 1) if threads is None else int(threads)
        if req_threads < 1:
            raise ValueError("请检查试验次数与线程数")
        use_threads = min(req_threads, max(1, len(psutil.Process().cpu_affinity()) - 1))
        self.interrupted.pop(symbol, None)
        job = dict(
            status="running",
            progress=float(cp.get("progress") or 0),
            message=f"正在恢复断点续训，最多 {use_threads} 个 CPU 线程",
            version=version,
            strategy=strategy,
            trials=trials,
            threads=use_threads,
            history_days=cp.get("history_days", "full"),
            stage=str(cp.get("stage") or "init"),
            resumable=False,
        )
        self.state["train:" + symbol] = job
        self.tasks[symbol] = asyncio.create_task(
            self.run(symbol, strategy, version, trials, use_threads, job, resume=True)
        )
        self.changed("jobs")

    def discard(self, symbol, *, quiet=False):
        if symbol in self.tasks:
            if quiet:
                return
            raise ValueError("训练正在进行中，无法放弃断点")
        removed = self._discard_interrupted_dir(symbol)
        key = "train:" + symbol
        existing = self.state.get(key)
        cleared = False
        if existing and existing.get("status") in ("interrupted", "error"):
            self.state.pop(key, None)
            cleared = True
            self.changed("jobs")
        if not removed and not cleared and not quiet:
            raise ValueError("没有可放弃的训练断点")

    def _cleanup_job(self, symbol):
        self.manual.discard(symbol)
        self.suspended.discard(symbol)
        self.processes.pop(symbol, None)
        group = self.windows_groups.pop(symbol, None)
        if group is not None:
            try:
                close = getattr(group, "Close", None)
                if callable(close):
                    close()
            except Exception:
                pass
        self.tasks.pop(symbol, None)

    def _apply_cancel(self, symbol, output, job, discard):
        if discard or not output.is_dir():
            self.interrupted.pop(symbol, None)
            if not (output / REPORT_FILENAME).is_file():
                shutil.rmtree(output, ignore_errors=True)
        if discard:
            self.state.pop("train:" + symbol, None)
            return
        checkpoint = _read_checkpoint(output)
        if (
            checkpoint is not None
            and checkpoint.get("stage") != "done"
            and not (output / REPORT_FILENAME).is_file()
        ):
            checkpoint["version"] = output.name
            self.interrupted[symbol] = checkpoint
            job.update(_interrupted_job_state(checkpoint))
            job.update(
                status="interrupted",
                message="训练已手动停止，断点已保留，可继续续训",
                resumable=True,
            )
        else:
            job.update(status="interrupted", message="训练已手动停止", resumable=False)

    async def _terminate_process(self, symbol, proc):
        pid = proc.pid
        if symbol in self.suspended:
            try:
                psutil.Process(pid).resume()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            self.suspended.discard(symbol)
        try:
            parent = psutil.Process(pid)
            for child in parent.children(recursive=True):
                try:
                    if child.status() == psutil.STATUS_STOPPED:
                        child.resume()
                    child.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        group = self.windows_groups.pop(symbol, None)
        if group is not None:
            try:
                close = getattr(group, "Close", None)
                if callable(close):
                    close()
            except Exception:
                pass
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except TimeoutError:
            pass

    async def cancel(self, symbol, discard=False):
        task = self.tasks.get(symbol)
        if task is None:
            raise ValueError("找不到正在运行的训练任务")
        self.cancel_requests[symbol] = bool(discard)
        self.manual.discard(symbol)
        proc = self.processes.get(symbol)
        if proc is not None and proc.returncode is None:
            await self._terminate_process(symbol, proc)
        elif not task.done():
            task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=10)
        except asyncio.CancelledError:
            pass
        except TimeoutError:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        # A task cancelled before its coroutine starts never runs its finally block.
        if self.cancel_requests.pop(symbol, None) is not None:
            job = self.state.get("train:" + symbol, {})
            version = str(job.get("version") or "")
            if version:
                self._apply_cancel(
                    symbol,
                    self.root / "models" / version,
                    job,
                    bool(discard),
                )
            else:
                self.state.pop("train:" + symbol, None)
            self._cleanup_job(symbol)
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

    async def run(self, symbol, name, version, trials, threads, job, *, resume=False):
        output = self.root / "models" / version
        try:
            strategy = name if name in BUILTIN_STRATEGIES else str(output / "strategy.py")
            async with self.resources.acquire(symbol, threads) as threads:
                while symbol in self.manual or self.pressure:
                    self.apply_pause(symbol)
                    await asyncio.sleep(0.25)
                job.update(
                    message=(
                        f"恢复 FreqAI 断点续训 · {threads} 线程"
                        if resume
                        else f"初始化 FreqAI · {threads} 线程"
                    )
                )
                self.changed("jobs")
                env = {
                    **os.environ,
                    "OMP_NUM_THREADS": str(threads),
                    "OPENBLAS_NUM_THREADS": "1",
                    "POLARS_MAX_THREADS": str(threads),
                    "RAYON_NUM_THREADS": str(threads),
                }
                log_mode = "a" if resume else "w"
                with (output / "train.log").open(log_mode, encoding="utf-8") as log:
                    if resume:
                        print(f"\n--- Resume training ({now_ms()}) ---", file=log, flush=True)
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "btc_select.runtime.jobs",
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
                report = json.loads((output / REPORT_FILENAME).read_text(encoding="utf-8"))
                self.store.add_model(symbol, name, version, now_ms(), report)
                self.interrupted.pop(symbol, None)
                self.changed("models")
                job.update(
                    status="done",
                    progress=100,
                    message="报告已生成，请查看各方向的验收结果",
                    stage="done",
                    resumable=False,
                )
        except asyncio.CancelledError:
            if symbol not in self.cancel_requests:
                raise
            self._apply_cancel(symbol, output, job, bool(self.cancel_requests[symbol]))
        except Exception as exc:
            if symbol in self.cancel_requests:
                self._apply_cancel(symbol, output, job, bool(self.cancel_requests[symbol]))
            else:
                cp = _read_checkpoint(output)
                if (
                    cp is not None
                    and not (output / REPORT_FILENAME).is_file()
                    and cp.get("stage") != "done"
                ):
                    cp["version"] = version
                    self.interrupted[symbol] = cp
                    job.update(_interrupted_job_state(cp, status="error", error_message=str(exc)))
                else:
                    job.update(status="error", message=str(exc), resumable=False)
        finally:
            self.cancel_requests.pop(symbol, None)
            self.changed("jobs")
            proc = self.processes.get(symbol)
            if proc and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass
            self._cleanup_job(symbol)


if __name__ == "__main__":
    sys.exit(worker(*sys.argv[1:]))
