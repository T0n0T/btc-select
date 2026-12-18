"""Resumable, gap-repaired 15m OKX OHLCV history synchronization and atomic Feather storage."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import inspect
import math
import os
from pathlib import Path
import time
from typing import Any
import uuid

import ccxt
import pandas as pd

from .candles import COLUMNS, PERIOD_MS, STEP_MS
from .market import Market, normalize_symbol


_RECENT_CANDLES_BAR_LIMIT = 1000
_CANDLES_PAGE_LIMIT = 300
_HISTORY_PAGE_LIMIT = 300
_FILE_SUFFIX = "_USDT_USDT-15m-futures.feather"
_TRANSIENT_ERRORS = (
    ccxt.RateLimitExceeded,
    ccxt.DDoSProtection,
    ccxt.RequestTimeout,
    ccxt.NetworkError,
    ccxt.ExchangeNotAvailable,
    asyncio.TimeoutError,
    TimeoutError,
    OSError,
)


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns, UTC]"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        }
    )


def _latest_closed_open_ms(now_ms: int) -> int:
    return (now_ms // STEP_MS) * STEP_MS - STEP_MS


def _bars_dict_to_frame(
    bars: dict[int, tuple[float, float, float, float, float]], *, max_open_ms: int
) -> pd.DataFrame:
    if not bars:
        return _empty_frame()
    rows = [
        (ts, *vals)
        for ts, vals in sorted(bars.items())
        if ts >= 0 and ts % STEP_MS == 0 and ts <= max_open_ms
    ]
    if not rows:
        return _empty_frame()
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"], unit="ms", utc=True).astype("datetime64[ns, UTC]")
    for col in COLUMNS[1:]:
        frame[col] = frame[col].astype("float64")
    return frame.reset_index(drop=True)


def _normalize_frame(frame: pd.DataFrame, *, max_open_ms: int) -> pd.DataFrame:
    if frame is None or frame.empty:
        return _empty_frame()
    if not set(COLUMNS).issubset(frame.columns):
        return _empty_frame()
    df = frame.loc[:, COLUMNS].copy()
    dates = pd.to_datetime(df["date"], utc=True, errors="coerce")
    valid = dates.notna()
    for col in COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        valid &= df[col].notna()
    df = df.loc[valid].copy()
    if df.empty:
        return _empty_frame()

    df["date"] = dates.loc[df.index].astype("datetime64[ns, UTC]")
    ts_ms = df["date"].astype("int64") // 1_000_000
    aligned = (ts_ms >= 0) & ((ts_ms % STEP_MS) == 0) & (ts_ms <= max_open_ms)
    df = df.loc[aligned].copy()
    if df.empty:
        return _empty_frame()

    df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    for col in COLUMNS[1:]:
        df[col] = df[col].astype("float64")
    return df


def _frame_to_bars_dict(frame: pd.DataFrame) -> dict[int, tuple[float, float, float, float, float]]:
    if frame.empty:
        return {}
    ts_ms = (frame["date"].astype("datetime64[ns, UTC]").astype("int64") // 1_000_000).tolist()
    opens = frame["open"].astype("float64").tolist()
    highs = frame["high"].astype("float64").tolist()
    lows = frame["low"].astype("float64").tolist()
    closes = frame["close"].astype("float64").tolist()
    volumes = frame["volume"].astype("float64").tolist()
    return {
        int(t): (float(o), float(h), float(low), float(c), float(v))
        for t, o, h, low, c, v in zip(ts_ms, opens, highs, lows, closes, volumes, strict=True)
    }


def _extract_valid_rows(
    raw_rows: list[list[Any]] | None,
    *,
    min_open_ms: int = 0,
    max_open_ms: int,
    step_ms: int = STEP_MS,
) -> dict[int, tuple[float, float, float, float, float]]:
    parsed: dict[int, tuple[float, float, float, float, float]] = {}
    for row in raw_rows or []:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        try:
            ts = int(float(row[0]))
            o = float(row[1])
            h = float(row[2])
            low = float(row[3])
            c = float(row[4])
            v = float(row[5])
        except (TypeError, ValueError):
            continue
        if ts < min_open_ms or ts > max_open_ms or (ts % step_ms) != 0:
            continue
        if not (
            math.isfinite(o)
            and math.isfinite(h)
            and math.isfinite(low)
            and math.isfinite(c)
            and math.isfinite(v)
        ):
            continue
        parsed[ts] = (o, h, low, c, v)
    return parsed


def _find_gaps(sorted_ts: list[int]) -> list[tuple[int, int]]:
    gaps: list[tuple[int, int]] = []
    for prev_ts, next_ts in zip(sorted_ts, sorted_ts[1:], strict=False):
        if next_ts - prev_ts > STEP_MS:
            gaps.append((prev_ts + STEP_MS, next_ts - STEP_MS))
    return gaps


async def _emit_progress(progress: Callable[[float], Any] | None, value: float) -> None:
    if progress is None:
        return
    clamped = float(max(0.0, min(1.0, value)))
    res = progress(clamped)
    if inspect.isawaitable(res):
        await res


async def fetch_chart_preview(
    market: Market,
    symbol: str,
    period: str,
    *,
    now_ms: int | None = None,
    before_ms: int | None = None,
    limit: int = _CANDLES_PAGE_LIMIT,
    max_pages: int = 1,
) -> list[dict[str, float | int]]:
    """Fetch recent UTC OHLCV bars directly from OKX for charting without touching Feather."""
    step_ms = PERIOD_MS.get(period)
    if step_ms is None:
        raise ValueError("不支持的 K 线周期")
    plain = normalize_symbol(symbol)
    if hasattr(market, "ensure_markets"):
        try:
            await market.ensure_markets()
        except asyncio.CancelledError:
            raise
        except _TRANSIENT_ERRORS:
            pass
    current_ms = (
        int(now_ms)
        if now_ms is not None
        else (int(market.now_ms()) if hasattr(market, "now_ms") else int(time.time() * 1000))
    )
    current_bucket_ms = (current_ms // step_ms) * step_ms
    max_open_ms = (
        min(current_bucket_ms, int(before_ms) - 1)
        if before_ms is not None
        else current_bucket_ms
    )
    if max_open_ms < 0:
        return []

    target_count = max(1, int(limit))
    page_limit = max(1, min(_CANDLES_PAGE_LIMIT, target_count))
    bars: dict[int, tuple[float, float, float, float, float]] = {}
    until: int | None = int(before_ms) if before_ms is not None else None
    force_history = False

    for _ in range(max(1, int(max_pages))):
        if before_ms is not None and len(bars) >= target_count:
            break
        if force_history:
            ohlcv_type = "HistoryCandles"
        elif until is not None and until < current_bucket_ms - _RECENT_CANDLES_BAR_LIMIT * step_ms:
            ohlcv_type = "HistoryCandles"
        else:
            ohlcv_type = "Candles"

        params: dict[str, Any] = {"type": ohlcv_type}
        if until is not None:
            params["until"] = until
        raw = await market.fetch_ohlcv(plain, period, since=None, limit=page_limit, params=params)
        valid = _extract_valid_rows(
            raw,
            min_open_ms=0,
            max_open_ms=max_open_ms,
            step_ms=step_ms,
        )

        if before_ms is not None and ohlcv_type == "Candles" and (not raw or not valid):
            force_history = True
            ohlcv_type = "HistoryCandles"
            params = {"type": ohlcv_type, "until": until}
            raw = await market.fetch_ohlcv(plain, period, since=None, limit=page_limit, params=params)
            valid = _extract_valid_rows(
                raw,
                min_open_ms=0,
                max_open_ms=max_open_ms,
                step_ms=step_ms,
            )

        if not raw or not valid:
            break

        added = 0
        for ts, vals in valid.items():
            if ts not in bars:
                added += 1
            bars[ts] = vals
        if added == 0:
            break

        next_until = min(valid)
        if next_until <= 0 or (until is not None and next_until >= until):
            break

        if before_ms is None:
            if len(raw or []) < page_limit:
                break
        else:
            if len(bars) >= target_count:
                break
            if ohlcv_type == "Candles" and len(raw or []) < page_limit:
                force_history = True

        until = next_until

    sorted_bars = [
        {
            "time": ts // 1000,
            "open": vals[0],
            "high": vals[1],
            "low": vals[2],
            "close": vals[3],
            "volume": vals[4],
        }
        for ts, vals in sorted(bars.items())
    ]
    if before_ms is not None:
        return sorted_bars[-target_count:]
    return sorted_bars


class History:
    """Atomic per-symbol 15m Feather cache and resumable OKX history sync."""

    def __init__(
        self,
        root: Path,
        market: Market,
        *,
        flush_every_pages: int = 10,
        max_retries: int = 3,
        retry_base_delay_s: float = 0.5,
    ) -> None:
        self._root = Path(root)
        self._market = market
        self._flush_every_pages = max(1, int(flush_every_pages))
        self._max_retries = max(0, int(max_retries))
        self._retry_base_delay_s = max(0.01, float(retry_base_delay_s))
        self._symbol_locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, symbol: str) -> asyncio.Lock:
        lock = self._symbol_locks.get(symbol)
        if lock is None:
            lock = asyncio.Lock()
            self._symbol_locks[symbol] = lock
        return lock

    def _now_ms(self) -> int:
        if hasattr(self._market, "now_ms"):
            return int(self._market.now_ms())
        return int(time.time() * 1000)

    def _futures_dir(self) -> Path:
        return self._root / "futures"

    def _feather_path(self, symbol: str) -> Path:
        plain = normalize_symbol(symbol)
        return self._futures_dir() / f"{plain}{_FILE_SUFFIX}"

    def _legacy_paths(self, symbol: str) -> list[Path]:
        plain = normalize_symbol(symbol)
        return [
            self._root / f"{plain}{_FILE_SUFFIX}",
            self._root / f"{plain}.feather",
        ]

    def _existing_file(self, symbol: str) -> Path | None:
        primary = self._feather_path(symbol)
        if primary.is_file():
            return primary
        for candidate in self._legacy_paths(symbol):
            if candidate.is_file():
                return candidate
        return None

    def symbols(self) -> list[str]:
        """Return sorted list of cached plain symbols under root."""
        found: set[str] = set()
        for directory in (self._futures_dir(), self._root):
            if not directory.is_dir():
                continue
            for path in directory.iterdir():
                if not path.is_file() or path.name.startswith(".") or path.suffix != ".feather":
                    continue
                if path.name.endswith(_FILE_SUFFIX):
                    sym = path.name[: -len(_FILE_SUFFIX)]
                elif directory == self._root:
                    sym = path.stem
                else:
                    continue
                if sym:
                    found.add(normalize_symbol(sym))
        return sorted(found)

    def read(self, symbol: str) -> pd.DataFrame:
        """Read cached closed 15m OHLCV candles with Freqtrade columns and UTC date."""
        plain = normalize_symbol(symbol)
        path = self._existing_file(plain)
        if path is None:
            return _empty_frame()
        raw = pd.read_feather(path)
        return _normalize_frame(raw, max_open_ms=_latest_closed_open_ms(self._now_ms()))

    def delete(self, symbol: str) -> None:
        """Delete cached Feather data and any orphaned temp files for symbol."""
        plain = normalize_symbol(symbol)
        candidates = [self._feather_path(plain), *self._legacy_paths(plain)]
        for path in candidates:
            if path.exists():
                path.unlink(missing_ok=True)
            parent = path.parent
            if parent.is_dir():
                prefix = f".{path.name}."
                for entry in parent.iterdir():
                    if entry.name.startswith(prefix) and entry.name.endswith(".tmp"):
                        entry.unlink(missing_ok=True)

    def _load_bars_sync(self, symbol: str) -> dict[int, tuple[float, float, float, float, float]]:
        return _frame_to_bars_dict(self.read(symbol))

    def _save_bars_sync(
        self,
        symbol: str,
        bars: dict[int, tuple[float, float, float, float, float]],
        *,
        max_open_ms: int,
    ) -> None:
        frame = _bars_dict_to_frame(bars, max_open_ms=max_open_ms)
        if frame.empty:
            return
        target = self._feather_path(symbol)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            try:
                frame.to_feather(tmp_path, compression="lz4", compression_level=9)
            except Exception:
                frame.to_feather(tmp_path)
            # Windows FlushFileBuffers requires a writable handle.
            with open(tmp_path, "rb+") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    async def _save_bars_async(
        self,
        symbol: str,
        bars: dict[int, tuple[float, float, float, float, float]],
        *,
        max_open_ms: int,
    ) -> None:
        await asyncio.to_thread(self._save_bars_sync, symbol, dict(bars), max_open_ms=max_open_ms)

    async def _fetch_page_with_retry(
        self,
        symbol: str,
        *,
        since: int | None,
        until: int | None,
        limit: int,
        ohlcv_type: str | None = None,
    ) -> list[list[Any]]:
        params: dict[str, Any] = {}
        if until is not None:
            params["until"] = int(until)
        if ohlcv_type is not None:
            params["type"] = ohlcv_type

        attempt = 0
        while True:
            try:
                return await self._market.fetch_ohlcv(
                    symbol,
                    "15m",
                    since=since,
                    limit=limit,
                    params=params,
                )
            except asyncio.CancelledError:
                raise
            except _TRANSIENT_ERRORS:
                if attempt >= self._max_retries:
                    raise
                delay = self._retry_base_delay_s * (2**attempt)
                attempt += 1
                await asyncio.sleep(delay)

    def _page_spec(self, anchor_ms: int, now_ms: int) -> tuple[int, str]:
        if anchor_ms >= now_ms - _RECENT_CANDLES_BAR_LIMIT * STEP_MS:
            return _CANDLES_PAGE_LIMIT, "Candles"
        return _HISTORY_PAGE_LIMIT, "HistoryCandles"

    async def sync(
        self,
        symbol: str,
        progress: Callable[[float], None],
        *,
        incremental: bool = False,
    ) -> None:
        """Synchronize 15m closed candles for symbol (full+gap-repair or incremental top-up)."""
        plain = normalize_symbol(symbol)
        async with self._lock_for(plain):
            if hasattr(self._market, "ensure_markets"):
                try:
                    await self._market.ensure_markets()
                except asyncio.CancelledError:
                    raise
                except _TRANSIENT_ERRORS:
                    pass
                self._market.resolve_symbol(plain)

            bars = await asyncio.to_thread(self._load_bars_sync, plain)
            now_ms = self._now_ms()
            latest_closed_ms = _latest_closed_open_ms(now_ms)

            if incremental:
                if not bars:
                    await _emit_progress(progress, 1.0)
                    return
                await self._sync_incremental(plain, bars, latest_closed_ms, progress)
                return

            await self._sync_full(plain, bars, latest_closed_ms, progress)

    async def _flush_if_needed(
        self,
        symbol: str,
        bars: dict[int, tuple[float, float, float, float, float]],
        dirty_pages: int,
        *,
        max_open_ms: int,
        force: bool = False,
    ) -> int:
        if dirty_pages <= 0:
            return 0
        if not force and dirty_pages < self._flush_every_pages:
            return dirty_pages
        await self._save_bars_async(symbol, bars, max_open_ms=max_open_ms)
        return 0

    async def _flush_on_interrupt(
        self,
        symbol: str,
        bars: dict[int, tuple[float, float, float, float, float]],
        dirty_pages: int,
        *,
        max_open_ms: int,
    ) -> None:
        if dirty_pages <= 0 or not bars:
            return
        try:
            await self._save_bars_async(symbol, bars, max_open_ms=max_open_ms)
        except asyncio.CancelledError:
            self._save_bars_sync(symbol, bars, max_open_ms=max_open_ms)

    async def _fetch_forward_range(
        self,
        symbol: str,
        bars: dict[int, tuple[float, float, float, float, float]],
        start_ms: int,
        end_ms: int,
        *,
        latest_closed_ms: int,
        on_page: Callable[[int, int], Any],
    ) -> int:
        dirty_pages = 0
        cursor = start_ms
        while cursor <= end_ms:
            now_ms = self._now_ms()
            win_limit, _ = self._page_spec(cursor, now_ms)
            win_end = min(end_ms, cursor + (win_limit - 1) * STEP_MS)
            limit, ohlcv_type = self._page_spec(cursor, now_ms)
            raw = await self._fetch_page_with_retry(
                symbol,
                since=cursor,
                until=win_end + 1,
                limit=limit,
                ohlcv_type=ohlcv_type,
            )
            valid = _extract_valid_rows(raw, min_open_ms=cursor, max_open_ms=min(win_end, latest_closed_ms))
            changed = False
            for ts, vals in valid.items():
                if bars.get(ts) != vals:
                    changed = True
                bars[ts] = vals
            if changed:
                dirty_pages += 1

            if len(valid) >= limit:
                newest_ts = max(valid)
                next_cursor = newest_ts + STEP_MS if newest_ts < win_end else win_end + STEP_MS
            else:
                next_cursor = win_end + STEP_MS
            if next_cursor <= cursor:
                next_cursor = cursor + STEP_MS

            dirty_pages = await on_page(dirty_pages, min(next_cursor - STEP_MS, end_ms))
            cursor = next_cursor
        return dirty_pages

    async def _sync_incremental(
        self,
        symbol: str,
        bars: dict[int, tuple[float, float, float, float, float]],
        latest_closed_ms: int,
        progress: Callable[[float], None],
    ) -> None:
        existing_end = max(bars)
        if existing_end >= latest_closed_ms:
            await _emit_progress(progress, 1.0)
            return

        await _emit_progress(progress, 0.0)
        start_ms = existing_end + STEP_MS
        span = max(STEP_MS, latest_closed_ms - existing_end)
        dirty_pages = 0
        last_pct = 0.0

        async def on_page(dirty: int, reached_ms: int) -> int:
            nonlocal dirty_pages, last_pct
            dirty_pages = await self._flush_if_needed(
                symbol, bars, dirty_pages + dirty, max_open_ms=latest_closed_ms
            )
            pct = max(last_pct, min(0.99, (reached_ms - existing_end) / span))
            last_pct = pct
            await _emit_progress(progress, pct)
            return 0

        try:
            await self._fetch_forward_range(
                symbol,
                bars,
                start_ms,
                latest_closed_ms,
                latest_closed_ms=latest_closed_ms,
                on_page=on_page,
            )
            await self._flush_if_needed(symbol, bars, dirty_pages, max_open_ms=latest_closed_ms, force=True)
            dirty_pages = 0
            await _emit_progress(progress, 1.0)
        except BaseException:
            await self._flush_on_interrupt(symbol, bars, dirty_pages, max_open_ms=latest_closed_ms)
            raise

    async def _sync_full(
        self,
        symbol: str,
        bars: dict[int, tuple[float, float, float, float, float]],
        latest_closed_ms: int,
        progress: Callable[[float], None],
    ) -> None:
        listing_ms = (
            self._market.listing_time_ms(symbol) if hasattr(self._market, "listing_time_ms") else None
        )
        aligned_listing = (listing_ms // STEP_MS) * STEP_MS if listing_ms is not None else None

        sorted_existing = sorted(bars)
        gaps = _find_gaps(sorted_existing) if sorted_existing else []
        head_start = (sorted_existing[-1] + STEP_MS) if sorted_existing else None
        tail_end = (sorted_existing[0] - STEP_MS) if sorted_existing else latest_closed_ms

        total_bars_est = 0
        if head_start is not None and head_start <= latest_closed_ms:
            total_bars_est += (latest_closed_ms - head_start) // STEP_MS + 1
        for g_start, g_end in gaps:
            total_bars_est += (g_end - g_start) // STEP_MS + 1
        if aligned_listing is not None and tail_end >= aligned_listing:
            total_bars_est += (tail_end - aligned_listing) // STEP_MS + 1
        elif tail_end >= 0:
            total_bars_est += 100

        done_bars = 0
        last_pct = 0.0
        dirty_pages = 0

        async def report_done(delta_bars: int) -> None:
            nonlocal done_bars, last_pct
            done_bars += max(0, delta_bars)
            if total_bars_est > 0 and aligned_listing is not None:
                pct = min(0.99, done_bars / total_bars_est)
            else:
                # Smooth asymptotic progress when listing timestamp is unavailable.
                pct = min(0.98, 1.0 - 1.0 / (1.0 + done_bars / 500.0))
            if pct > last_pct:
                last_pct = pct
                await _emit_progress(progress, pct)

        await _emit_progress(progress, 0.0)

        try:
            # 1. Head top-up up to latest closed bar.
            if head_start is not None and head_start <= latest_closed_ms:
                prev_cursor = head_start - STEP_MS

                async def on_head_page(dirty: int, reached_ms: int) -> int:
                    nonlocal dirty_pages, prev_cursor
                    dirty_pages = await self._flush_if_needed(
                        symbol, bars, dirty_pages + dirty, max_open_ms=latest_closed_ms
                    )
                    step_bars = max(0, (reached_ms - prev_cursor) // STEP_MS)
                    prev_cursor = reached_ms
                    await report_done(step_bars)
                    return 0

                await self._fetch_forward_range(
                    symbol,
                    bars,
                    head_start,
                    latest_closed_ms,
                    latest_closed_ms=latest_closed_ms,
                    on_page=on_head_page,
                )

            # 2. Internal gap repair.
            for g_start, g_end in gaps:
                prev_cursor = g_start - STEP_MS

                async def on_gap_page(dirty: int, reached_ms: int) -> int:
                    nonlocal dirty_pages, prev_cursor
                    dirty_pages = await self._flush_if_needed(
                        symbol, bars, dirty_pages + dirty, max_open_ms=latest_closed_ms
                    )
                    step_bars = max(0, (reached_ms - prev_cursor) // STEP_MS)
                    prev_cursor = reached_ms
                    await report_done(step_bars)
                    return 0

                await self._fetch_forward_range(
                    symbol,
                    bars,
                    g_start,
                    g_end,
                    latest_closed_ms=latest_closed_ms,
                    on_page=on_gap_page,
                )

            # 3. Backward tail backfill to earliest available exchange history.
            cursor_end = tail_end
            min_bound = max(0, aligned_listing - 96 * STEP_MS) if aligned_listing is not None else 0
            while cursor_end >= min_bound:
                now_ms = self._now_ms()
                limit, ohlcv_type = self._page_spec(cursor_end, now_ms)
                win_start = max(min_bound, cursor_end - (limit - 1) * STEP_MS)
                limit, ohlcv_type = self._page_spec(win_start, now_ms)
                win_start = max(min_bound, cursor_end - (limit - 1) * STEP_MS)
                raw = await self._fetch_page_with_retry(
                    symbol,
                    since=win_start,
                    until=cursor_end + 1,
                    limit=limit,
                    ohlcv_type=ohlcv_type,
                )
                valid = _extract_valid_rows(
                    raw,
                    min_open_ms=win_start,
                    max_open_ms=min(cursor_end, latest_closed_ms),
                )
                if valid:
                    changed = False
                    for ts, vals in valid.items():
                        if bars.get(ts) != vals:
                            changed = True
                        bars[ts] = vals
                    if changed:
                        dirty_pages += 1
                    oldest_ts = min(valid)
                    if len(valid) >= limit and oldest_ts > win_start:
                        next_cursor = oldest_ts - STEP_MS
                    else:
                        next_cursor = win_start - STEP_MS
                    if next_cursor >= cursor_end:
                        next_cursor = cursor_end - STEP_MS
                    dirty_pages = await self._flush_if_needed(
                        symbol, bars, dirty_pages, max_open_ms=latest_closed_ms
                    )
                    await report_done(max(1, (cursor_end - next_cursor) // STEP_MS))
                    cursor_end = next_cursor
                    continue

                # Empty window: probe once without a tight `since` bound to jump multi-day
                # exchange maintenance outages, or confirm the true start of listing history.
                probe = await self._fetch_page_with_retry(
                    symbol,
                    since=None,
                    until=cursor_end + 1,
                    limit=_HISTORY_PAGE_LIMIT,
                    ohlcv_type="HistoryCandles",
                )
                probe_valid = _extract_valid_rows(
                    probe,
                    min_open_ms=0,
                    max_open_ms=min(cursor_end, latest_closed_ms),
                )
                if not probe_valid:
                    break

                changed = False
                for ts, vals in probe_valid.items():
                    if bars.get(ts) != vals:
                        changed = True
                    bars[ts] = vals
                if changed:
                    dirty_pages += 1
                oldest_ts = min(probe_valid)
                next_cursor = oldest_ts - STEP_MS
                if next_cursor >= cursor_end:
                    break
                dirty_pages = await self._flush_if_needed(
                    symbol, bars, dirty_pages, max_open_ms=latest_closed_ms
                )
                await report_done(max(1, (cursor_end - next_cursor) // STEP_MS))
                cursor_end = next_cursor

            await self._flush_if_needed(symbol, bars, dirty_pages, max_open_ms=latest_closed_ms, force=True)
            dirty_pages = 0
            await _emit_progress(progress, 1.0)
        except BaseException:
            await self._flush_on_interrupt(symbol, bars, dirty_pages, max_open_ms=latest_closed_ms)
            raise
