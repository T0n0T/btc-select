"""Local command service. One market subscription, one SQLite owner, two desktop windows."""

import asyncio
from collections import OrderedDict
import os
import re
import sys
import traceback
from contextlib import AsyncExitStack
from tempfile import TemporaryDirectory
from pathlib import Path

from .candles import PERIOD_MS, STEP_MS, to_chart
from .history import History, fetch_chart_preview
from .jobs import Jobs, now_ms, protocol_stream
from .ipc import serve_commands
from .market import Market
from .replay import close_times, replay
from .signals import TIERS
from .store import Store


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
        self.sync_locks = {}
        self.jobs = Jobs(self.root, self.store, self.mark)
        self.watched = self.store.get("watchlist", ["BTC", "ETH"])
        self.markets = self.store.get("markets", [])
        self.quotes = {s: {**q, "online": False} for s, q in self.store.get("quotes", {}).items()}
        self.data = self.store.get("data", {})
        self.trends = {s: self.store.cursor(s)["trend"] for s in self.data if self.store.cursor(s)["time"]}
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

    def check_boundary(self, now):
        if self.boundary != now // STEP_MS:
            self.boundary = now // STEP_MS
            self.mark("signals")
            if self.has_pending:
                self.mark("models")

    async def start(self):
        for symbol, meta in self.data.items():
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
                checked = coverage(await asyncio.to_thread(self.history.read, symbol))
            except Exception as exc:
                checked = dict(status="error", error=str(exc))
            # A sync or deletion while the read was running supersedes this
            # result. Never hold a control lock across a background file read.
            if symbol in self.restoring:
                self.restoring.discard(symbol)
                meta = self.data.setdefault(symbol, dict(status="synced", progress=100, error=""))
                meta.update(checked)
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
            meta.update(coverage(frame))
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
                        self.trends[symbol] = result[0]["trend"]
                        self.mark("trends")
                        if result[1] or result[2]:
                            self.signal_revision += 1
                            self.mark("signals", "signalRevision")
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
        return ["Baseline", *sorted(p.stem for p in self.plugins.glob("*.py"))]

    async def import_strategy(self, filename, source):
        if (
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,80}\.py", filename)
            or filename == "Baseline.py"
            or len(source.encode()) > 1_000_000
        ):
            raise ValueError("请选择不超过 1 MB 的 Python 策略，使用英文字母、数字和下划线命名")
        path = self.plugins / filename

        def validate(candidate):
            # Freqtrade and CZSC imports can themselves be slow on the first import.
            from .strategy import validate_strategy

            candidate.write_text(source, encoding="utf-8")
            validate_strategy(str(candidate))

        async with self.import_lock:
            if path.exists():
                raise ValueError("同名策略已经存在，请改名后导入")
            with TemporaryDirectory(dir=self.plugins) as tmp:
                candidate = Path(tmp) / filename
                await asyncio.to_thread(validate, candidate)
                # Publish atomically only after validation, without overwriting another import.
                os.link(candidate, path)
            self.mark("strategies")
            return path.stem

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
            self.has_pending = any(m["pending"] for m in patch["models"])
        if initial or "strategies" in fields:
            patch["strategies"] = self.strategies()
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
        ttl_ms = {"15m": 20_000, "4h": 45_000, "1d": 60_000}[period]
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

    async def handle(self, method, params):
        # SQLite writes and other short mutations never yield. Only sync controls
        # on the same symbol need serialization with one another.
        if method in ("sync", "pause_sync", "resume_sync", "delete_data"):
            symbols = set(params["symbols"]) if method == "sync" else {params["symbol"]}
            async with AsyncExitStack() as locks:
                for symbol in sorted(symbols):
                    await locks.enter_async_context(self.sync_locks.setdefault(symbol, asyncio.Lock()))
                return await self._handle(method, params)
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
        if method == "threshold":
            if params["value"] not in TIERS:
                raise ValueError("请选择已验证的档位")
            self.store.schedule_threshold(now_ms(), int(params["value"]))
            self.tier = int(params["value"])
            self.mark("threshold", "signals")
            return
        if method == "import_strategy":
            return await self.import_strategy(params["filename"], params["source"])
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
            self.restoring.discard(symbol)
            self.data.pop(symbol, None)
            self.trends.pop(symbol, None)
            for key in [k for k in self.preview_cache if k[0] == symbol]:
                self.preview_cache.pop(key, None)
            for key in [k for k in self.preview_before_cache if k[0] == symbol]:
                self.preview_before_cache.pop(key, None)
            for key in [k for k in self.preview_before_locks if k[0] == symbol]:
                self.preview_before_locks.pop(key, None)
            self.mark("trends", "data")
            self.store.put("data", self.data)
        elif method == "train":
            if not self.data.get(symbol, {}).get("count") or self.data[symbol]["gaps"]:
                raise ValueError("请先同步连续的 15 分钟历史数据")
            if params["strategy"] not in self.strategies():
                raise ValueError("策略不存在")
            self.jobs.start(
                symbol,
                params["strategy"],
                int(params["trials"]),
                int(params["threads"]),
            )
        elif method in ("pause_train", "resume_train"):
            self.jobs.pause(symbol, method == "pause_train")
        elif method == "activate":
            self.store.activate(symbol, params["version"], now_ms())
            self.mark("models", "signals")
        else:
            raise ValueError("未知指令")

    async def close(self):
        self._started = False
        tasks = [*self.background, *self.downloads.values(), *self.jobs.tasks.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.market.close()
        self.store.put("quotes", self.quotes)
        self.store.put("data", self.data)
        self.store.db.close()


async def serve(root, stream):
    app = Desktop(root)
    await app.start()
    try:
        await serve_commands(app, sys.stdin, stream)
    finally:
        await app.close()


if __name__ == "__main__":
    asyncio.run(serve(sys.argv[1], protocol_stream()))
