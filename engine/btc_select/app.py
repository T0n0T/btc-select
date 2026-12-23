"""Local command service. One market subscription, one SQLite owner, two desktop windows."""

import asyncio
from collections import OrderedDict
import logging
import os
import re
import shutil
import sys
import traceback
from contextlib import AsyncExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4

from . import BUILTIN_STRATEGIES
from .runtime.candles import PERIOD_MS, STEP_MS, to_chart
from .runtime.history import History, fetch_chart_preview
from .runtime.jobs import Jobs, now_ms, protocol_stream
from .runtime.ipc import serve_commands
from .runtime.market import Market
from .runtime.market_direction import (
    DEFAULT_RULE,
    closed_bars,
    closed_windows,
    ma_direction,
    validate_rule,
)
from .runtime.trend_pattern import pattern_direction
from .ml.model_packages import export_model_package, prepare_model_package_import, validate_model_inference
from .runtime.replay import close_times, replay
from .ml.signals import TIERS
from .runtime.store import Store
from .ml.validation import DEFAULT_HISTORY_DAYS, training_history, validate_history_days

log = logging.getLogger("btc_select.app")


def coverage(frame):
    if frame.empty:
        return dict(start=None, end=None, count=0, gaps=0)
    times = close_times(frame)
    start, end = int(times.iloc[0]) - STEP_MS, int(times.iloc[-1])
    return dict(
        start=start,
        end=end,
        count=len(frame),
        gaps=(end - start) // STEP_MS - len(frame),
    )


class Desktop:
    def __init__(self, root, market=None, history=None):
        self.root = Path(root).resolve()
        self.plugins = self.root / "strategies"
        self.plugins.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.root)
        self.market = market or Market(proxy=os.getenv("BTC_SELECT_PROXY"))
        self.history = history or History(self.root / "data", self.market)
        self.changed = asyncio.Event()
        self.dirty = set()
        self.quote_updates = set()
        self.sent_maps = {}
        self.signal_revision = 0
        self.chart_slots = asyncio.Semaphore(2)
        self.query_slots = asyncio.Semaphore(3)
        self.preview_cache = {}
        self.preview_locks = {}
        self.preview_before_cache = OrderedDict()
        self.preview_before_locks = {}
        self.import_lock = asyncio.Lock()
        self.model_lock = asyncio.Lock()
        self.sync_locks = {}
        self.jobs = Jobs(self.root, self.store, self.mark)
        self.watched = self.store.get("watchlist", ["BTC", "ETH"])
        self.markets = self.store.get("markets", [])
        self.quotes = {s: {**q, "online": False} for s, q in self.store.get("quotes", {}).items()}
        self.data = self.store.get("data", {})
        self.trend_rule = validate_rule(self.store.get("trend_display_rule", DEFAULT_RULE))
        self.strategy_trends = {
            s: self.store.cursor(s)["trend"] for s in self.data if self.store.cursor(s)["time"]
        }
        self.trends = {}
        self.direction_windows = {}
        self.direction_bars = {}
        for symbol in self.data:
            self._refresh_display_trend(symbol, now_ms())
        self.recovering = set(self.watched)
        self.error = ""
        self.downloads = {}
        self.retry_after = {}
        self.restoring = set()
        self.slots = asyncio.Semaphore(3)
        self.background = []
        self._started = False
        self.tier = self.store.threshold()
        self.boundary = now_ms() // STEP_MS
        self.has_pending = False

    def mark(self, *fields):
        self.dirty.update(fields)
        self.changed.set()

    def _refresh_display_trend(self, symbol, now):
        rule = self.trend_rule
        if rule["mode"] == "hidden":
            direction = None
        elif rule["mode"] == "ma":
            direction = ma_direction(self.direction_windows.get(symbol, {}), rule, now)
        elif rule["mode"] == "macd_engulf":
            direction = pattern_direction(self.direction_bars.get(symbol, {}), rule, now)
        else:
            direction = self.strategy_trends.get(symbol)
        if self.data.get(symbol, {}).get("count") and direction:
            if self.trends.get(symbol) == direction:
                return False
            self.trends[symbol] = direction
        elif symbol in self.trends:
            self.trends.pop(symbol, None)
        else:
            return False
        return True

    def _refresh_display_trends(self, now):
        changed = False
        for symbol in self.data:
            changed |= self._refresh_display_trend(symbol, now)
        return changed

    def check_boundary(self, now):
        if self.boundary != now // STEP_MS:
            self.boundary = now // STEP_MS
            self.mark("signals")
            if self._refresh_display_trends(now):
                self.mark("trends")
            if self.has_pending:
                self.mark("models")

    async def start(self):
        for meta in self.data.values():
            if meta["status"] == "syncing" or (meta.get("incremental") and meta["status"] == "paused"):
                meta["status"] = "synced" if meta.get("incremental") else "paused"
        # Publish the saved state immediately, then examine local files without
        # delaying IPC startup or allowing replay against unverified coverage.
        self.restoring = set(self.history.symbols())
        self._started = True
        self.background = [
            asyncio.create_task(self.restore_history()),
            asyncio.create_task(
                self.market.run(
                    lambda: self.watched.copy(),
                    self.set_markets,
                    self.set_quote,
                    self.set_error,
                )
            ),
            asyncio.create_task(self.maintain()),
        ]

    async def restore_history(self):
        for symbol in sorted(self.restoring):
            if symbol not in self.restoring:
                continue
            try:
                frame = await asyncio.to_thread(self.history.read, symbol)
                checked = coverage(frame)
                now = now_ms()
                self.direction_windows[symbol] = closed_windows(frame, now)
                self.direction_bars[symbol] = closed_bars(frame, now)
            except Exception as exc:
                checked = dict(status="error", error=str(exc))
            # A sync or deletion while the read was running supersedes this
            # result. Never hold a control lock across a background file read.
            if symbol in self.restoring:
                self.restoring.discard(symbol)
                meta = self.data.setdefault(symbol, dict(status="synced", progress=100, error=""))
                meta.update(checked)
                if self._refresh_display_trend(symbol, now_ms()):
                    self.mark("trends")
                self.mark("data")

    def set_markets(self, markets):
        if markets == self.markets:
            return
        self.markets = markets
        self.mark("markets")
        self.store.put("markets", markets)

    def set_quote(self, symbol, quote):
        if symbol in self.watched:
            self.quotes[symbol] = quote
            self.quote_updates.add(symbol)
            self.mark("quotes")
            if quote["online"]:
                self.set_error("")
            else:
                self.recovering.add(symbol)

    def set_error(self, message):
        if self.error != message:
            self.error = message
            if message:
                log.warning("market error: %s", message)
            self.mark("error")

    def online(self, symbol):
        return self.quotes.get(symbol, {}).get("online", False)

    async def maintain(self):
        last_saved = 0
        while True:
            now = now_ms()
            self.check_boundary(now)
            boundary = (now - 2000) // STEP_MS * STEP_MS
            self.jobs.throttle()
            if now - last_saved >= 15000:
                self.store.put("quotes", self.quotes)
                last_saved = now
            for symbol in self.watched:
                data = self.data.get(symbol, {})
                if not self.online(symbol):
                    self.recovering.add(symbol)
                    continue
                if symbol in self.restoring or symbol in self.downloads or not data.get("initialized"):
                    continue
                if data["status"] == "paused" or self.retry_after.get(symbol, 0) > now:
                    continue
                if (data.get("end") or 0) < boundary or self.store.cursor(symbol)["time"] < boundary:
                    self.schedule(symbol, incremental=True)
                else:
                    self.recovering.discard(symbol)
            await asyncio.sleep(3)

    def schedule(self, symbol, incremental=False):
        if symbol in self.downloads:
            return
        self.restoring.discard(symbol)
        meta = self.data.setdefault(symbol, dict(start=None, end=None, count=0, gaps=0))
        meta.update(status="syncing", progress=0, error="", incremental=incremental)
        self.store.put("data", self.data)
        self.mark("data")
        self.downloads[symbol] = asyncio.create_task(self.download(symbol, incremental))

    async def download(self, symbol, incremental):
        meta = self.data[symbol]

        def progress(fraction):
            meta["progress"] = round(fraction * 100, 2)
            self.mark("data")

        try:
            async with self.slots:
                await self.history.sync(symbol, progress, incremental=incremental)
            frame = await asyncio.to_thread(self.history.read, symbol)
            now = now_ms()
            self.direction_windows[symbol] = closed_windows(frame, now)
            self.direction_bars[symbol] = closed_bars(frame, now)
            meta.update(coverage(frame))
            if symbol in self.watched and self._refresh_display_trend(symbol, now_ms()):
                self.mark("trends")
            if not meta["count"]:
                raise ValueError("OKX 尚未返回已收盘 K 线，请重试")
            if meta["gaps"]:
                meta["initialized"] = False
                raise ValueError("存在未修复的 15 分钟缺口，请重试补齐")
            meta.update(initialized=True, progress=100)
            if symbol in self.watched and self.online(symbol):
                now = now_ms()
                cursor = self.store.cursor(symbol)
                if cursor["time"] < meta["end"]:
                    result = await asyncio.to_thread(
                        replay,
                        frame,
                        symbol,
                        self.root,
                        self.store.timeline(symbol),
                        self.store.thresholds(),
                        cursor,
                        self.store.pending(symbol),
                        now,
                        symbol in self.recovering,
                    )
                    if symbol in self.watched and self.online(symbol):
                        self.store.commit_bars(symbol, *result)
                        self.strategy_trends[symbol] = result[0]["trend"]
                        if result[1] or result[2]:
                            self.signal_revision += 1
                            self.mark("signals", "signalRevision")
                if self._refresh_display_trend(symbol, now_ms()):
                    self.mark("trends")
                if self.online(symbol):
                    self.recovering.discard(symbol)
            meta.update(status="synced")
        except asyncio.CancelledError:
            meta.update(status="paused")
            meta.update(coverage(await asyncio.to_thread(self.history.read, symbol)))
            raise
        except Exception as exc:
            self.retry_after[symbol] = now_ms() + 30000
            meta.update(status="error", error=str(exc) or type(exc).__name__)
            log.error("sync failed for %s: %s", symbol, exc)
            if not incremental:
                try:
                    meta.update(coverage(await asyncio.to_thread(self.history.read, symbol)))
                except (OSError, ValueError):
                    pass
            traceback.print_exc()
        finally:
            self.downloads.pop(symbol, None)
            self.store.put("data", self.data)
            self.mark("data")

    def strategies(self):
        builtin = set(BUILTIN_STRATEGIES)
        plugins = sorted(p.stem for p in self.plugins.glob("*.py") if p.stem not in builtin)
        return [*BUILTIN_STRATEGIES, *plugins]

    async def import_strategy(self, filename, source, overwrite=False):
        if (
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,80}\.py", filename)
            or Path(filename).stem in BUILTIN_STRATEGIES
            or len(source.encode()) > 1_000_000
        ):
            raise ValueError("请选择不超过 1 MB 的 Python 策略，使用英文字母、数字和下划线命名")
        path = self.plugins / filename

        def validate(candidate):
            # Freqtrade and CZSC imports can themselves be slow on the first import.
            from .strategies.loader import validate_strategy

            candidate.write_text(source, encoding="utf-8")
            validate_strategy(str(candidate))

        async with self.import_lock:
            if path.exists() and not overwrite:
                raise ValueError("同名策略已经存在，请改名后导入")
            with TemporaryDirectory(dir=self.plugins) as tmp:
                candidate = Path(tmp) / filename
                await asyncio.to_thread(validate, candidate)
                # Publish atomically only after validation, without overwriting another import.
                if overwrite:
                    os.replace(candidate, path)
                else:
                    os.link(candidate, path)
            self.mark("strategies")
            return path.stem

    async def delete_strategy(self, name):
        if not isinstance(name, str):
            raise ValueError("无效的策略名称")
        if name in BUILTIN_STRATEGIES:
            raise ValueError("内置策略不可删除")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,80}", name):
            raise ValueError("无效的策略名称")
        path = self.plugins / f"{name}.py"
        if path.parent.resolve() != self.plugins.resolve():
            raise ValueError("策略路径超出允许范围")
        if not path.is_file():
            raise ValueError("找不到该自定义策略")
        for symbol in self.jobs.tasks:
            job = self.jobs.state.get("train:" + symbol, {})
            if job.get("strategy") == name:
                raise ValueError(f"策略 {name} 正在用于 {symbol} 的训练任务，请先停止训练")
        path.unlink()
        self.mark("strategies")

    def _model_dir(self, version):
        if (
            not isinstance(version, str)
            or not version
            or version in (".", "..")
            or Path(version).name != version
            or Path(version).is_absolute()
            or Path(version).drive
        ):
            raise ValueError("无效的模型版本目录")
        models_root = (self.root / "models").resolve()
        target = self.root / "models" / version
        if target.is_symlink() or target.resolve().parent != models_root:
            raise ValueError("模型版本目录超出允许范围")
        return target

    async def delete_model(self, symbol, version):
        async with self.model_lock:
            target = self._model_dir(version)
            for task_symbol in self.jobs.tasks:
                job = self.jobs.state.get("train:" + task_symbol, {})
                if job.get("version") == version:
                    raise ValueError("该版本正在训练中，无法删除")
            self.store.delete_model(symbol, version, now_ms())
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            elif target.exists():
                target.unlink()
            self.mark("models")

    async def export_model(self, symbol, version, path=None):
        if not isinstance(symbol, str) or not symbol or not isinstance(version, str) or not version:
            raise ValueError("缺少有效的模型合约或版本参数")
        if path is not None and not isinstance(path, (str, os.PathLike)):
            raise ValueError("无效的模型包导出路径")
        async with self.model_lock:
            record = self.store.get_model(symbol, version)
            if record is None:
                raise ValueError("找不到该合约的模型版本")
            return await asyncio.to_thread(
                export_model_package,
                root=self.root,
                symbol=symbol,
                version=version,
                record=record,
                destination=path,
            )

    async def import_model(self, path, overwrite=False):
        if isinstance(path, os.PathLike) or (isinstance(path, str) and path.strip()):
            source_path = Path(path).expanduser()
        else:
            raise ValueError("请选择有效的模型包文件")
        models_root = self.root / "models"
        models_root.mkdir(parents=True, exist_ok=True)
        async with self.model_lock:
            with TemporaryDirectory(prefix=".btcmodel-import-", dir=models_root) as temp:
                info = await asyncio.to_thread(
                    prepare_model_package_import,
                    source_path,
                    Path(temp),
                )
                version = info["version"]
                symbol = info["symbol"]
                strategy = info["strategy"]
                target = self._model_dir(version)
                for task_symbol in self.jobs.tasks:
                    job = self.jobs.state.get("train:" + task_symbol, {})
                    if job.get("version") == version:
                        raise ValueError("该版本正在训练中，无法覆盖")
                existing_record = self.store.get_model_by_version(version)
                if existing_record is not None or target.exists():
                    if not overwrite:
                        if existing_record is not None:
                            raise ValueError(
                                "模型版本已存在；仅可删除的空闲版本允许勾选覆盖，否则请先手动删除"
                            )
                        raise ValueError("模型版本已存在")
                    if existing_record is not None:
                        self.store.validate_model_replaceable(symbol, version, now_ms())
                staged = Path(temp) / "model"
                if not staged.is_dir():
                    raise ValueError("模型包缺少 model 目录")
                backup_path: Path | None = None
                installed = False
                try:
                    if target.exists():
                        backup_candidate = models_root / f".btcmodel-backup-{uuid4().hex}"
                        os.replace(target, backup_candidate)
                        backup_path = backup_candidate
                    os.replace(staged, target)
                    installed = True
                    self.store.save_imported_model(
                        symbol,
                        strategy,
                        version,
                        int(info["created"]),
                        info["report"],
                        overwrite=overwrite,
                        now=now_ms(),
                    )
                except Exception:
                    if installed and target.exists():
                        shutil.rmtree(target, ignore_errors=True)
                    if backup_path is not None and backup_path.exists():
                        if target.exists():
                            shutil.rmtree(target, ignore_errors=True)
                        os.replace(backup_path, target)
                    raise
                else:
                    if backup_path is not None and backup_path.exists():
                        shutil.rmtree(backup_path, ignore_errors=True)
                self.mark("models")
                return {
                    "version": version,
                    "symbol": symbol,
                    "strategy": strategy,
                    "warnings": list(info["warnings"]),
                }

    def model_transfer_info(self):
        exports_dir = self.root / "exports"
        imports_dir = self.root / "imports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        imports_dir.mkdir(parents=True, exist_ok=True)
        files = []
        try:
            candidates = list(imports_dir.iterdir())
        except OSError:
            candidates = []
        for path in candidates:
            if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".zip":
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            files.append(
                {
                    "path": str(path.resolve()),
                    "filename": path.name,
                    "size": size,
                }
            )
        files.sort(key=lambda item: item["filename"].lower())
        return {
            "exportsDir": str(exports_dir.resolve()),
            "importsDir": str(imports_dir.resolve()),
            "importFiles": files[:200],
        }

    def changes(self, initial=False):
        """Called on the event loop. Only changed sections touch SQLite."""
        now = now_ms()
        self.check_boundary(now)
        fields = self.dirty
        self.dirty = set()
        self.changed.clear()
        values = {
            "watchlist": self.watched,
            "markets": self.markets,
            "threshold": self.tier,
            "error": self.error,
            "signalRevision": self.signal_revision,
            "trendRule": self.trend_rule,
        }
        patch = {k: v for k, v in values.items() if initial or k in fields}
        for name, entries in (("data", self.data), ("jobs", self.jobs.state)):
            if initial or name in fields:
                # Progress callbacks mutate these flat dictionaries in place.
                old = self.sent_maps.get(name, {})
                current = {k: v.copy() for k, v in entries.items()}
                self.sent_maps[name] = current
                if initial:
                    patch[name] = current
                else:
                    delta = {k: v for k, v in current.items() if old.get(k) != v}
                    delta.update(dict.fromkeys(old.keys() - current.keys()))
                    if delta:
                        patch[name] = delta
        if initial or "watchlist" in fields:
            fields.update(("quotes", "signals", "trends"))
            self.quote_updates = set(self.watched)
        if "quotes" in fields:
            patch["quotes"] = {s: self.quotes[s] for s in self.quote_updates if s in self.quotes}
            self.quote_updates.clear()
        if "trends" in fields:
            patch["trends"] = {
                s: self.trends[s]
                for s in self.watched
                if s in self.trends and self.data.get(s, {}).get("count")
            }
        if initial or "models" in fields:
            patch["models"] = self.store.models(now)
            self.has_pending = self.store.has_future_activation(now)
        if initial or "strategies" in fields:
            patch["strategies"] = self.strategies()
            patch["builtinStrategies"] = list(BUILTIN_STRATEGIES)
        if "signals" in fields:
            patch["signals"] = self.store.live_signals(now, self.tier, self.watched)
        return patch

    def _has_online_feed(self, symbol):
        if not self._started:
            return False
        return (
            self.online(symbol)
            or any(q.get("online", False) for q in self.quotes.values())
            or (
                bool(getattr(self.market, "_markets_loaded", False))
                and bool(getattr(self.market, "online", False))
            )
        )

    async def _fetch_remote_preview(self, symbol, period, *, now, need_full, refresh):
        ttl_ms = {"15m": 20_000, "1h": 30_000, "4h": 45_000, "1d": 60_000}[period]
        key = (symbol, period)
        lock = self.preview_locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self.preview_cache.get(key)
            if (
                not refresh
                and cached is not None
                and (now - cached[0]) < ttl_ms
                and (cached[1] or not need_full)
            ):
                return cached[2]
            limit = 300 if need_full else 5
            max_pages = 2 if (need_full and period == "15m") else 1
            bars = await fetch_chart_preview(
                self.market,
                symbol,
                period,
                now_ms=now,
                limit=limit,
                max_pages=max_pages,
            )
            self.preview_cache[key] = (now, need_full, bars)
            if len(self.preview_cache) > 64:
                oldest = min(self.preview_cache, key=lambda item: self.preview_cache[item][0])
                if oldest != key:
                    self.preview_cache.pop(oldest, None)
            return bars

    async def _fetch_remote_preview_before(
        self, symbol, period, *, before_sec, limit, now, refresh=False
    ):
        ttl_ms = 120_000
        key = (symbol, period, int(before_sec), int(limit))
        lock = self.preview_before_locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self.preview_before_cache.get(key)
            if not refresh and cached is not None and (now - cached[0]) < ttl_ms:
                self.preview_before_cache.move_to_end(key)
                return cached[1]
            bars = await fetch_chart_preview(
                self.market,
                symbol,
                period,
                now_ms=now,
                before_ms=int(before_sec) * 1000,
                limit=int(limit),
                max_pages=3,
            )
            self.preview_before_cache[key] = (now, bars)
            self.preview_before_cache.move_to_end(key)
            while len(self.preview_before_cache) > 128:
                self.preview_before_cache.popitem(last=False)
            if len(self.preview_before_locks) > 128:
                for stale_key in list(self.preview_before_locks):
                    if stale_key not in self.preview_before_cache:
                        stale_lock = self.preview_before_locks.get(stale_key)
                        if stale_lock is not None and not stale_lock.locked():
                            self.preview_before_locks.pop(stale_key, None)
                    if len(self.preview_before_locks) <= 128:
                        break
            return bars

    async def _get_candles(
        self, symbol, period, *, refresh=False, allow_remote=None, before=None, limit=None
    ):
        step_ms = PERIOD_MS.get(period)
        if step_ms is None:
            raise ValueError("不支持的 K 线周期")
        now = int(self.market.now_ms()) if hasattr(self.market, "now_ms") else now_ms()
        can_remote = self._has_online_feed(symbol) if allow_remote is None else bool(allow_remote)

        if before is not None:
            before_sec = int(before)
            raw_limit = 300 if limit is None else int(limit)
            page_limit = max(1, min(1500, raw_limit))
            async with self.chart_slots:
                local_bars = await asyncio.to_thread(
                    lambda: to_chart(self.history.read(symbol), period, before=before_sec, limit=page_limit)
                )
            if len(local_bars) >= page_limit or not can_remote:
                return local_bars

            remote_before_sec = local_bars[0]["time"] if local_bars else before_sec
            need_count = page_limit - len(local_bars)
            try:
                remote_bars = await self._fetch_remote_preview_before(
                    symbol,
                    period,
                    before_sec=remote_before_sec,
                    limit=need_count,
                    now=now,
                    refresh=refresh,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if local_bars:
                    return local_bars
                raise ValueError(f"无法获取 {symbol} {period} 在线 K 线：{exc}") from exc

            merged = {bar["time"]: bar for bar in local_bars if bar["time"] < before_sec}
            for bar in remote_bars:
                if bar["time"] < remote_before_sec:
                    merged[bar["time"]] = bar
            if not merged:
                return []
            return [merged[ts] for ts in sorted(merged)][-page_limit:]

        raw_limit = 500 if limit is None else int(limit)
        page_limit = max(1, min(1500, raw_limit))
        async with self.chart_slots:
            local_bars = await asyncio.to_thread(
                lambda: to_chart(self.history.read(symbol), period, limit=page_limit)
            )
        step_sec = step_ms // 1000
        current_bucket_sec = ((now // step_ms) * step_ms) // 1000
        prev_closed_sec = current_bucket_sec - step_sec
        meta = self.data.get(symbol, {})
        if not can_remote:
            return local_bars

        last_local = local_bars[-1]["time"] if local_bars else None
        need_full = (
            not local_bars
            or (not meta.get("initialized") and (len(local_bars) < 300 or last_local < prev_closed_sec))
            or (last_local is not None and last_local < prev_closed_sec)
        )
        need_tail = last_local is None or last_local < current_bucket_sec or refresh
        if not need_full and not need_tail:
            return local_bars

        try:
            remote_bars = await self._fetch_remote_preview(
                symbol, period, now=now, need_full=need_full, refresh=refresh
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if local_bars:
                return local_bars
            raise ValueError(f"无法获取 {symbol} {period} 在线 K 线：{exc}") from exc

        if not remote_bars:
            return local_bars
        merged = {bar["time"]: bar for bar in local_bars}
        for bar in remote_bars:
            merged[bar["time"]] = bar
        return [merged[ts] for ts in sorted(merged)][-page_limit:]

    def research_service(self):
        if not hasattr(self, "research"):
            from .research.service import Research
            self.research = Research(self)
        return self.research

    async def handle(self, method, params):
        if method == "agent_request":
            return await self.research_service().agent_request(params)
        if method == "research":
            action = params.get("action")
            if not isinstance(action, str):
                raise ValueError("缺少研究动作")
            return await self.research_service().handle(action, {k: v for k, v in params.items() if k != "action"})
        # SQLite writes and other short mutations never yield. Only sync controls
        # on the same symbol need serialization with one another.
        if method in ("sync", "pause_sync", "resume_sync", "delete_data"):
            symbols = set(params["symbols"]) if method == "sync" else {params["symbol"]}
            async with AsyncExitStack() as locks:
                for symbol in sorted(symbols):
                    await locks.enter_async_context(self.sync_locks.setdefault(symbol, asyncio.Lock()))
                return await self._handle(method, params)
        if method == "strategy_meta":
            strategy = str(params.get("strategy") or "").strip()
            if strategy not in self.strategies():
                raise ValueError("策略不存在")
            strategy_ref = (
                strategy
                if strategy in BUILTIN_STRATEGIES
                else str(self.plugins / (strategy + ".py"))
            )
            async with self.query_slots:
                from .strategies.loader import strategy_meta

                return await asyncio.to_thread(strategy_meta, strategy_ref, display_name=strategy)
        if method in ("signal_page", "model_report", "model_metrics"):
            readers = {
                "signal_page": self.store.signal_page,
                "model_report": self.store.model_report,
                "model_metrics": self.store.model_metrics,
            }
            async with self.query_slots:
                return await asyncio.to_thread(readers[method], **params)
        return await self._handle(method, params)

    async def _handle(self, method, params):
        capacity = int(params.get("capacity", 16))
        if method == "trend_rule":
            rule = validate_rule(params.get("value"))
            self.trend_rule = rule
            self.store.put("trend_display_rule", rule)
            self._refresh_display_trends(now_ms())
            self.mark("trendRule", "trends")
            return
        if method == "threshold":
            if params["value"] not in TIERS:
                raise ValueError("请选择已验证的档位")
            self.store.schedule_threshold(now_ms(), int(params["value"]))
            self.tier = int(params["value"])
            self.mark("threshold", "signals")
            return
        if method == "import_strategy":
            return await self.import_strategy(
                params["filename"],
                params["source"],
                bool(params.get("overwrite", False)),
            )
        if method == "delete_strategy":
            await self.delete_strategy(params["name"])
            return
        if method == "delete_model":
            await self.delete_model(params["symbol"], params["version"])
            return
        if method == "export_model":
            return await self.export_model(
                params.get("symbol"),
                params.get("version"),
                params.get("path"),
            )
        if method == "import_model":
            return await self.import_model(
                params.get("path"),
                bool(params.get("overwrite", False)),
            )
        if method == "model_transfer_info":
            return await asyncio.to_thread(self.model_transfer_info)
        if method == "deactivate":
            self.store.deactivate(params["symbol"], now_ms())
            self.mark("models", "signals")
            return
        if method == "sync":
            symbols = set(params["symbols"])
            if not symbols or not symbols.issubset(set(self.watched) | self.data.keys()):
                raise ValueError("请先选择自选或已有本地数据的合约")
            for symbol in symbols:
                self.schedule(symbol)
            return
        symbol = params["symbol"]
        if method == "add":
            if symbol not in self.markets or symbol in self.watched:
                raise ValueError("请选择尚未添加的 OKX USDT 永续合约")
            if len(self.watched) >= capacity:
                raise ValueError("已达到屏幕容量，请先移除其他合约")
            self.watched.append(symbol)
            self.mark("watchlist")
            self.store.put("watchlist", self.watched)
            self.recovering.add(symbol)
            return
        if method == "candles":
            if symbol not in self.watched and symbol not in self.data and symbol not in self.markets:
                raise ValueError("未找到该合约")
            return await self._get_candles(
                symbol,
                params["period"],
                refresh=bool(params.get("refresh", False)),
                allow_remote=params.get("remote"),
                before=params.get("before"),
                limit=params.get("limit"),
            )
        if symbol not in self.watched and symbol not in self.data:
            raise ValueError("未找到该合约")
        if method == "remove":
            self.watched.remove(symbol)
            self.mark("watchlist")
            self.store.put("watchlist", self.watched)
            self.quotes.pop(symbol, None)
        elif method == "pause_sync":
            task = self.downloads.get(symbol)
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self.downloads.pop(symbol, None)
                self.data[symbol]["status"] = "paused"
                self.data[symbol]["incremental"] = False
                self.mark("data")
                self.store.put("data", self.data)
        elif method == "resume_sync":
            self.schedule(symbol)
        elif method == "delete_data":
            if symbol in self.downloads or symbol in self.jobs.tasks:
                raise ValueError("请先暂停同步并等待训练完成")
            self.history.delete(symbol)
            self.jobs.discard(symbol, quiet=True)
            self.restoring.discard(symbol)
            self.data.pop(symbol, None)
            self.trends.pop(symbol, None)
            self.strategy_trends.pop(symbol, None)
            self.direction_windows.pop(symbol, None)
            self.direction_bars.pop(symbol, None)
            for key in [k for k in self.preview_cache if k[0] == symbol]:
                self.preview_cache.pop(key, None)
            for key in [k for k in self.preview_before_cache if k[0] == symbol]:
                self.preview_before_cache.pop(key, None)
            for key in [k for k in self.preview_before_locks if k[0] == symbol]:
                self.preview_before_locks.pop(key, None)
            self.mark("trends", "data")
            self.store.put("data", self.data)
        elif method == "train":
            days = validate_history_days(params.get("history_days", DEFAULT_HISTORY_DAYS))
            if not self.data.get(symbol, {}).get("count"):
                raise ValueError("请先同步连续的 15 分钟历史数据")
            if self.data[symbol]["gaps"]:
                selected = training_history(await asyncio.to_thread(self.history.read, symbol), days)
                if selected.empty or coverage(selected)["gaps"]:
                    raise ValueError("所选训练区间存在行情缺口，请先补齐 15 分钟数据")
            if params["strategy"] not in self.strategies():
                raise ValueError("策略不存在")
            raw_options = params.get("options")
            resolved_cfg = None
            if raw_options is not None:
                from .ml.training import build_desktop_training_config

                strategy_ref = (
                    params["strategy"]
                    if params["strategy"] in BUILTIN_STRATEGIES
                    else str(self.plugins / (params["strategy"] + ".py"))
                )
                resolved_cfg = await asyncio.to_thread(
                    build_desktop_training_config,
                    strategy_ref,
                    int(params["trials"]),
                    int(params["threads"]),
                    history_days=days,
                    options=raw_options,
                )
                resolved_cfg["strategy"] = params["strategy"]
            self.jobs.start(
                symbol,
                params["strategy"],
                int(params["trials"]),
                int(params["threads"]),
                history_days=days,
                config=resolved_cfg,
            )
        elif method == "pause_train":
            self.jobs.pause(symbol, True)
        elif method == "resume_train":
            if symbol in self.jobs.tasks:
                self.jobs.pause(symbol, False)
            elif symbol in self.jobs.interrupted:
                if not self.data.get(symbol, {}).get("count"):
                    raise ValueError("请先同步连续的 15 分钟历史数据")
                raw_threads = params.get("threads")
                self.jobs.resume_interrupted(
                    symbol, threads=int(raw_threads) if raw_threads is not None else None
                )
            else:
                raise ValueError("找不到训练任务")
        elif method == "discard_train":
            self.jobs.discard(symbol)
        elif method == "cancel_train":
            await self.jobs.cancel(symbol, discard=bool(params.get("discard", False)))
        elif method == "activate":
            async with self.model_lock:
                version = str(params["version"])
                if self.store.get_model(symbol, version) is None:
                    raise ValueError("找不到模型版本")
                target = self.root / "models" / version
                if target.is_symlink() or target.resolve().parent != (self.root / "models").resolve():
                    raise ValueError("模型目录路径不安全")
                manifest = await asyncio.to_thread(validate_model_inference, target)
                if manifest.get("symbol") != symbol or manifest.get("model_version") != version:
                    raise ValueError("模型目录与数据库中的版本或合约不一致")
                self.store.activate(symbol, version, now_ms())
            self.mark("models", "signals")
        else:
            raise ValueError("未知指令")

    async def close(self):
        self._started = False
        if hasattr(self, "research"):
            await self.research.jobs.close()
        tasks = [*self.background, *self.downloads.values(), *self.jobs.tasks.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.market.close()
        self.store.put("quotes", self.quotes)
        self.store.put("data", self.data)
        self.store.db.close()


async def serve(root, stream):
    log.info("engine starting: root=%s proxy_configured=%s", root, bool(os.getenv("BTC_SELECT_PROXY")))
    app = Desktop(root)
    await app.start()
    try:
        await serve_commands(app, sys.stdin, stream)
    finally:
        log.info("engine closing")
        await app.close()


if __name__ == "__main__":
    out = protocol_stream()
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="[%(levelname)s] [%(name)s] %(message)s",
        force=True,
    )
    asyncio.run(serve(sys.argv[1], out))
