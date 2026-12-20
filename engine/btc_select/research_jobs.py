"""Research workers share desktop admission but never register monitoring models."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import psutil

from .jobs import now_ms, protocol_stream, windows_worker_group
from .snapshots import digest, load_snapshot, write_json


def directory_bytes(folder):
    total = 0
    for path in folder.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
        except FileNotFoundError:
            pass
    return total


def trial_count(folder):
    """Use committed Optuna trials when available, including failed attempts."""
    import sqlite3

    path = folder / "optuna.sqlite3"
    if not path.exists():
        return 0
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            return db.execute("SELECT COUNT(*) FROM trials WHERE state<>'WAITING'").fetchone()[0]
    except sqlite3.Error:
        return None


class ResearchJobs:
    def __init__(self, root, repository, desktop_jobs, changed):
        self.root = root
        self.repository = repository
        self.desktop_jobs = desktop_jobs
        self.changed = changed
        self.tasks = {}
        self.items = {}
        self.processes = {}
        self.groups = {}
        self.reasons = {}
        self.suspended = set()
        self.closing = False
        self.on_evaluated = None
        self.on_freezing = None

    def directory(self, item):
        return (
            self.root
            / ("evaluations" if "evaluation_id" in item else "research/runs")
            / item.get("evaluation_id", item.get("run_id"))
        )

    def save(self, item):
        with self.repository.db:
            if "evaluation_id" in item:
                self.repository.save_evaluation(item)
            else:
                self.repository.save_run(item)

    def launch(self, item, spec, *, desktop_resume=False):
        key = item.get("evaluation_id", item.get("run_id"))
        if key in self.tasks:
            return
        directory = self.directory(item)
        directory.mkdir(parents=True, exist_ok=True)
        spec_path = directory / "request.json"
        if spec_path.exists():
            previous = json.loads(spec_path.read_text())
            if digest(previous) != digest(spec):
                raise ValueError("实验输入与原断点不一致")
        else:
            write_json(spec_path, spec)
        self.items[key] = item
        task = asyncio.create_task(
            self.run(item, {**spec, "principal": "desktop"} if desktop_resume else spec)
        )
        self.tasks[key] = task

        def finished(done):
            if done.cancelled() and key in self.items:
                item.update(
                    status="interrupted" if self.closing else "cancelled",
                    resumable=True,
                    trials_reserved=0,
                    runtime_reserved=0,
                    message="已停止，保留断点",
                )
                self.save(item)
                self.tasks.pop(key, None)
                self.items.pop(key, None)
                self.reasons.pop(key, None)

        task.add_done_callback(finished)

    def control(self, item, action):
        key = item.get("evaluation_id", item.get("run_id"))
        if key not in self.tasks:
            raise ValueError("任务尚未恢复或已经结束")
        item = self.items[key]
        if action == "pause":
            self.reasons.setdefault(key, set()).add("manual")
        elif action == "resume":
            self.reasons.setdefault(key, set()).discard("manual")
        elif action == "cancel":
            self.reasons.setdefault(key, set()).add("cancelled")
            self.tasks[key].cancel()
            return
        self.apply_pause(key, item)

    def apply_pause(self, key, item):
        reasons = self.reasons.setdefault(key, set())
        if self.desktop_jobs.pressure:
            reasons.add("resources")
        else:
            reasons.discard("resources")
        proc = self.processes.get(key)
        pause = bool(reasons)
        if proc and proc.returncode is None and pause != (key in self.suspended):
            try:
                process = psutil.Process(proc.pid)
                if pause:
                    process.suspend()
                    self.suspended.add(key)
                else:
                    process.resume()
                    self.suspended.discard(key)
            except psutil.NoSuchProcess:
                pass
        if "evaluation_id" not in item:
            status = "paused" if pause else "running" if proc else "queued"
            reason = next(iter(sorted(reasons)), "")
            if item["status"] != status or item.get("pause_reason") != reason:
                item.update(status=status, pause_reason=reason)
                self.save(item)

    async def stop_process(self, key):
        proc = self.processes.get(key)
        if proc is not None and proc.returncode is None:
            try:
                parent = psutil.Process(proc.pid)
                parent.resume()
                for child in parent.children(recursive=True):
                    try:
                        child.resume()
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                parent.kill()
            except psutil.NoSuchProcess:
                pass
            await proc.wait()
        group = self.groups.pop(key, None)
        if group is not None:
            group.Close()
        self.processes.pop(key, None)
        self.suspended.discard(key)

    def check_grant(self, spec):
        if spec.get("principal") == "desktop":
            return
        grant = self.repository.db.execute(
            "SELECT expires_at,revoked FROM research_grants WHERE id=?", (spec["principal"],)
        ).fetchone()
        grant_file = self.root / "research/grants" / (spec["principal"] + ".json")
        if not grant or grant["revoked"] or grant["expires_at"] <= now_ms() or not grant_file.is_file():
            raise PermissionError("研究授权已到期或撤销，断点已保留")

    async def run(self, item, spec):
        key = item.get("evaluation_id", item.get("run_id"))
        directory = self.directory(item)
        evaluation = "evaluation_id" in item
        spent = float(item.get("runtime_seconds", 0))
        mark = time.monotonic()
        try:
            async with self.desktop_jobs.resources.acquire(
                item["symbol"], spec["config"]["resources"]["threads"]
            ) as threads:
                if not evaluation:
                    self.check_grant(spec)
                while self.reasons.get(key) or self.desktop_jobs.pressure:
                    if not evaluation:
                        self.check_grant(spec)
                    self.apply_pause(key, item)
                    await asyncio.sleep(0.2)
                environment = {
                    **os.environ,
                    "OMP_NUM_THREADS": str(threads),
                    "OPENBLAS_NUM_THREADS": "1",
                    "POLARS_MAX_THREADS": str(threads),
                    "RAYON_NUM_THREADS": str(threads),
                    "PYTHONNOUSERSITE": "1",
                    "PYTHONUTF8": "1",
                }
                # Numeric threads may change on another machine. The frozen model/search inputs do not.
                item.update(
                    status="fitting" if evaluation else "running", actual_threads=threads, resumable=False
                )
                self.save(item)
                (directory / "sealed-permit.json").unlink(missing_ok=True)
                with (directory / "train.log").open("a", encoding="utf-8") as log:
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-u",
                        "-m",
                        "btc_select.research_jobs",
                        str(directory),
                        str(os.getpid()),
                        str(threads),
                        env=environment,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=log,
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                    )
                    self.processes[key] = proc
                    if sys.platform == "win32":
                        self.groups[key] = windows_worker_group(proc.pid)
                    mark = time.monotonic()

                    async def progress():
                        async for line in proc.stdout:
                            value = json.loads(line)
                            if value.get("event") == "before_sealed":
                                await self.on_freezing(item, directory)
                                write_json(
                                    directory / "sealed-permit.json", {"model_hash": item["model_hash"]}
                                )
                            item["progress"] = value.get("progress", item.get("progress", 0))
                            # Native library diagnostics are private, never return them to an agent.
                            item["message"] = "正在执行冻结验收" if evaluation else "正在执行研究训练"
                            self.save(item)

                    reader = asyncio.create_task(progress())
                    waiter = asyncio.create_task(proc.wait())
                    try:
                        while proc.returncode is None:
                            self.apply_pause(key, item)
                            current = time.monotonic()
                            if key not in self.suspended:
                                spent += current - mark
                            mark = current
                            item["runtime_seconds"] = round(spent, 3)
                            if not evaluation:
                                completed = await asyncio.to_thread(trial_count, directory)
                                if completed is not None:
                                    item["trials_used"] = completed
                                item["disk_bytes"] = await asyncio.to_thread(directory_bytes, directory)
                                if spent >= spec["config"]["resources"]["max_runtime_seconds"]:
                                    self.reasons.setdefault(key, set()).add("budget")
                                    raise TimeoutError("运行时间额度已耗尽，断点已保留")
                                if item["disk_bytes"] > spec["config"]["resources"]["max_disk_bytes"]:
                                    raise OSError("实验磁盘额度已耗尽，断点已保留")
                                self.check_grant(spec)
                            self.save(item)
                            if reader.done():
                                reader.result()
                            await asyncio.wait({waiter}, timeout=0.5)
                        await reader
                        if await proc.wait():
                            raise RuntimeError("训练进程退出，桌面可查看实验日志并恢复断点")
                    finally:
                        reader.cancel()
                        waiter.cancel()
                        await asyncio.gather(reader, waiter, return_exceptions=True)
                if key not in self.suspended:
                    spent += time.monotonic() - mark
                if not evaluation:
                    self.check_grant(spec)
                    if spent >= spec["config"]["resources"]["max_runtime_seconds"]:
                        raise TimeoutError("运行时间额度已耗尽，断点已保留")
                    if (
                        await asyncio.to_thread(directory_bytes, directory)
                        > spec["config"]["resources"]["max_disk_bytes"]
                    ):
                        raise OSError("实验磁盘额度已耗尽，断点已保留")
                result_path = directory / ("report.json" if evaluation else "research-report.json")
                report = await asyncio.to_thread(lambda: json.loads(result_path.read_text(encoding="utf-8")))
                if evaluation:
                    await self.on_evaluated(item, report, directory)
                else:
                    item.update(
                        status="completed",
                        progress=100,
                        message="研究完成，等待比较与审核",
                        resumable=False,
                        report_hash=digest(report),
                    )
                self.save(item)
        except asyncio.CancelledError:
            await self.stop_process(key)
            item.update(
                status="interrupted" if self.closing else "cancelled",
                resumable=True,
                message="已停止，保留断点",
            )
            self.save(item)
        except Exception as exc:
            await self.stop_process(key)
            item.update(
                status="interrupted" if isinstance(exc, (TimeoutError, PermissionError)) else "failed",
                resumable=True,
                message=str(exc),
                pause_reason=next(iter(self.reasons.get(key, [])), ""),
            )
            self.save(item)
        finally:
            await self.stop_process(key)
            item["runtime_seconds"] = round(spent, 3)
            item["disk_bytes"] = await asyncio.to_thread(directory_bytes, directory)
            if not evaluation:
                count = await asyncio.to_thread(trial_count, directory)
                item["trials_used"] = count if count is not None else item["trials_reserved"]
                item["trials_reserved"] = 0
                item["runtime_reserved"] = 0
            self.save(item)
            self.tasks.pop(key, None)
            self.items.pop(key, None)
            self.reasons.pop(key, None)

    async def close(self):
        self.closing = True
        for task in list(self.tasks.values()):
            task.cancel()
        await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)


def worker(directory, parent, threads):
    stream = protocol_stream()
    if sys.platform.startswith("linux"):
        import ctypes

        ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
        if os.getppid() != int(parent):
            return 1
        os.nice(10)
    else:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    process = psutil.Process()
    process.cpu_affinity(sorted(process.cpu_affinity())[-int(threads) :])
    directory = Path(directory)
    spec = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    try:
        from .training import train, _runtime_versions

        if spec["runtime_versions"] != _runtime_versions():
            raise ValueError("引擎依赖版本变化，不能续训原实验")
        from .research import engine_hash

        if engine_hash() != spec["engine_hash"]:
            raise ValueError("引擎代码内容变化，不能执行原实验")
        strategy = spec["strategy"]
        if strategy not in spec["builtin_strategies"]:
            strategy_path = directory / "strategy.py"
            if digest(strategy_path.read_text(encoding="utf-8")) != spec["strategy_hash"]:
                raise ValueError("策略内容已变化")
            strategy = str(strategy_path)
        if digest(spec["config"]) != digest(json.loads((directory / "config.json").read_text())):
            raise ValueError("实验配置摘要不一致")
        frame = load_snapshot(Path(spec["data_dir"]), spec["snapshot_id"])
        config = {**spec["config"], "strategy": strategy}

        def progress(value, message):
            print(json.dumps({"progress": round(value * 100, 2)}), file=stream, flush=True)

        kwargs = {"config": config, "research_only": not spec["evaluation"], "selection_tier": str(spec["tier"])}
        if spec["evaluation"]:
            kwargs["frozen_selection"] = spec["selection"]
            kwargs["research_boundary"] = spec["sealed_start"]

            def before_sealed():
                print(json.dumps({"event": "before_sealed"}), file=stream, flush=True)
                deadline = time.monotonic() + 60
                permit = directory / "sealed-permit.json"
                while not permit.exists():
                    if time.monotonic() > deadline or not psutil.pid_exists(int(parent)):
                        raise TimeoutError("冻结确认未完成，未读取封存行情")
                    time.sleep(0.05)
                from .research import model_digest

                if json.loads(permit.read_text())["model_hash"] != model_digest(directory):
                    raise ValueError("冻结模型摘要不一致")
                return load_snapshot(Path(spec["data_dir"]), spec["snapshot_id"], sealed=True)

            kwargs["before_sealed"] = before_sealed
        else:
            kwargs["research_boundary"] = spec["sealed_start"]
        report = train(
            frame,
            spec["symbol"],
            strategy,
            directory,
            config["search"]["strategy_trials"],
            int(threads),
            progress,
            **kwargs,
        )
        if strategy not in spec["builtin_strategies"]:
            # Keep model metadata portable after moving out of the evaluation directory.
            report["strategy"] = "strategy.py"
            report["config"]["strategy"] = spec["strategy"]
            write_json(directory / "report.json", report)
            if spec["evaluation"]:
                manifest_path = directory / "manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest["strategy"] = "strategy.py"
                if "config" in manifest:
                    manifest["config"]["strategy"] = spec["strategy"]
                write_json(manifest_path, manifest)
        if not spec["evaluation"]:
            report.update(
                config=config,
                snapshot_id=spec["snapshot_id"],
                symbol=spec["symbol"],
                tier=spec["tier"],
                rules_version=spec["rules_version"],
            )
            write_json(directory / "research-report.json", report)
        return 0
    except Exception:
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(worker(*sys.argv[1:]))
