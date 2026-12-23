"""Offline tests for OKX Market adapter and resumable 15m History Feather cache."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import ccxt
from freqtrade.data.history.datahandlers.featherdatahandler import FeatherDataHandler
from freqtrade.enums import CandleType
import pandas as pd
import pytest

from btc_select.runtime.candles import COLUMNS, STEP_MS, aggregate
from btc_select.runtime.history import History
from btc_select.runtime.market import Market, _build_proxy_config, _detect_proxy


# 2026-12-01T00:00:00Z aligned to exact 15m boundary
BASE_MS = 1_796_083_200_000


def _make_bars(
    start_ms: int, count: int, *, step_ms: int = STEP_MS, base_price: float = 45000.0
) -> list[list[float]]:
    bars: list[list[float]] = []
    for idx in range(count):
        ts = start_ms + idx * step_ms
        o = base_price + idx
        bars.append([float(ts), o, o + 10.0, o - 5.0, o + 3.0, 100.0 + idx])
    return bars


class FakeRestExchange:
    """Offline mock mimicking CCXT OKX REST behavior (including Candles/HistoryCandles bounds)."""

    def __init__(
        self,
        *,
        bars_by_symbol: dict[str, list[list[float]]] | None = None,
        now_ms: int = BASE_MS + 600 * STEP_MS,
        fail_load_markets: Exception | None = None,
        fail_tickers: Exception | None = None,
        ohlcv_errors: list[Exception] | None = None,
        list_time_ms: int | None = None,
    ) -> None:
        self.bars_by_symbol = bars_by_symbol or {}
        self.now_ms_value = now_ms
        self.fail_load_markets = fail_load_markets
        self.fail_tickers = fail_tickers
        self.ohlcv_errors = list(ohlcv_errors or [])
        self.list_time_ms = list_time_ms
        self.markets: dict[str, Any] = {}
        self.closed = False
        self.ticker_calls = 0
        self.ohlcv_calls: list[dict[str, Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.call_times: list[float] = []
        self.ticker_prices: dict[str, float] = {
            "BTC/USDT:USDT": 45123.4,
            "ETH/USDT:USDT": 1412.5,
            "SOL/USDT:USDT": 56.78,
        }

    def milliseconds(self) -> int:
        return self.now_ms_value

    async def load_markets(self, reload: bool = False) -> dict[str, Any]:
        if self.fail_load_markets is not None:
            raise self.fail_load_markets
        list_time = str(self.list_time_ms) if self.list_time_ms is not None else "1573557408000"
        self.markets = {
            "BTC/USDT:USDT": {
                "id": "BTC-USDT-SWAP",
                "symbol": "BTC/USDT:USDT",
                "base": "BTC",
                "quote": "USDT",
                "settle": "USDT",
                "swap": True,
                "linear": True,
                "active": True,
                "info": {"state": "live", "listTime": list_time},
            },
            "ETH/USDT:USDT": {
                "id": "ETH-USDT-SWAP",
                "symbol": "ETH/USDT:USDT",
                "base": "ETH",
                "quote": "USDT",
                "settle": "USDT",
                "swap": True,
                "linear": True,
                "active": True,
                "info": {"state": "live", "listTime": list_time},
            },
            "SOL/USDT:USDT": {
                "id": "SOL-USDT-SWAP",
                "symbol": "SOL/USDT:USDT",
                "base": "SOL",
                "quote": "USDT",
                "settle": "USDT",
                "swap": True,
                "linear": True,
                "active": True,
                "info": {"state": "live", "listTime": list_time},
            },
            # Excluded markets: spot, inverse, USDC swap, non-live, inactive
            "BTC/USDT": {
                "id": "BTC-USDT",
                "symbol": "BTC/USDT",
                "base": "BTC",
                "quote": "USDT",
                "spot": True,
                "swap": False,
                "linear": True,
                "active": True,
                "info": {"state": "live"},
            },
            "BTC/USD:BTC": {
                "id": "BTC-USD-SWAP",
                "symbol": "BTC/USD:BTC",
                "base": "BTC",
                "quote": "USD",
                "settle": "BTC",
                "swap": True,
                "linear": False,
                "active": True,
                "info": {"state": "live"},
            },
            "XRP/USDT:USDT": {
                "id": "XRP-USDT-SWAP",
                "symbol": "XRP/USDT:USDT",
                "base": "XRP",
                "quote": "USDT",
                "settle": "USDT",
                "swap": True,
                "linear": True,
                "active": True,
                "info": {"state": "preopen"},
            },
            "DOGE/USDC:USDC": {
                "id": "DOGE-USDC-SWAP",
                "symbol": "DOGE/USDC:USDC",
                "base": "DOGE",
                "quote": "USDC",
                "settle": "USDC",
                "swap": True,
                "linear": True,
                "active": True,
                "info": {"state": "live"},
            },
            "ADA/USDT:USDT": {
                "id": "ADA-USDT-SWAP",
                "symbol": "ADA/USDT:USDT",
                "base": "ADA",
                "quote": "USDT",
                "settle": "USDT",
                "swap": True,
                "linear": True,
                "active": False,
                "info": {"state": "live"},
            },
        }
        return self.markets

    async def fetch_tickers(
        self, symbols: list[str] | None = None, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.ticker_calls += 1
        if self.fail_tickers is not None:
            raise self.fail_tickers
        out: dict[str, Any] = {}
        for sym in symbols or []:
            px = self.ticker_prices.get(sym, 100.0)
            out[sym] = {
                "symbol": sym,
                "last": px,
                "open": px / 1.02,
                "percentage": None,
                "timestamp": self.now_ms_value,
                "info": {"open24h": str(px / 1.02), "ts": str(self.now_ms_value)},
            }
        return out

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        since: int | None = None,
        limit: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> list[list[float]]:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.call_times.append(asyncio.get_running_loop().time())
        try:
            await asyncio.sleep(0.01)
            self.ohlcv_calls.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "since": since,
                    "limit": limit,
                    "params": dict(params or {}),
                }
            )
            if self.ohlcv_errors:
                err = self.ohlcv_errors.pop(0)
                if err is not None:
                    raise err

            rows = list(self.bars_by_symbol.get(symbol, []))
            until = (params or {}).get("until")
            filtered = rows
            if since is not None:
                filtered = [r for r in filtered if r[0] >= since]
            if until is not None:
                filtered = [r for r in filtered if r[0] < until]
            filtered.sort(key=lambda r: r[0])
            cap = int(limit or 100)
            # Simulate OKX returning the newest `cap` records within [since, until), sorted ascending by CCXT.
            if len(filtered) > cap:
                filtered = filtered[-cap:]
            return [list(r) for r in filtered]
        finally:
            self.in_flight -= 1

    async def close(self) -> None:
        self.closed = True


class FakeWsExchange:
    """Offline mock mimicking ccxt.pro.okx watch_tickers / un_watch_tickers."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.watched_calls: list[list[str]] = []
        self.unwatched_calls: list[list[str]] = []
        self.closed = False

    async def watch_tickers(self, symbols: list[str]) -> dict[str, Any]:
        self.watched_calls.append(list(symbols))
        item = await self.queue.get()
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            res = item(symbols)
            if asyncio.iscoroutine(res):
                return await res
            return res
        return item

    async def un_watch_tickers(self, symbols: list[str]) -> None:
        self.unwatched_calls.append(list(symbols))

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_market_filters_usdt_swaps_ws_push_and_dynamic_watchlist() -> None:
    rest = FakeRestExchange()
    ws = FakeWsExchange()
    market = Market(
        rest_exchange=rest,
        ws_exchange=ws,
        rest_min_interval_s=0.0,
        ws_watch_timeout_s=1.0,
        watchlist_poll_interval_s=0.02,
    )

    watchlist = ["BTC", "ETH"]
    markets_seen: list[list[str]] = []
    quotes_seen: list[tuple[str, dict[str, Any]]] = []
    errors_seen: list[str] = []

    task = asyncio.create_task(
        market.run(
            symbols=lambda: list(watchlist),
            on_markets=lambda m: markets_seen.append(m),
            on_quote=lambda s, q: quotes_seen.append((s, q)),
            on_error=lambda e: errors_seen.append(e),
        )
    )

    # Initial REST snapshot + first WS push
    await ws.queue.put(
        {
            "BTC/USDT:USDT": {
                "symbol": "BTC/USDT:USDT",
                "last": 46000.0,
                "percentage": 2.5,
                "timestamp": BASE_MS + 1000,
            },
        }
    )
    await asyncio.sleep(0.08)

    assert markets_seen == [["BTC", "ETH", "SOL"]]
    assert market.resolve_symbol("btc") == "BTC/USDT:USDT"
    with pytest.raises(ValueError):
        market.resolve_symbol("XRP")

    btc_quotes = [q for s, q in quotes_seen if s == "BTC"]
    assert btc_quotes[-1] == {"price": 46000.0, "change": 2.5, "at": BASE_MS + 1000, "online": True}
    assert any(s == "ETH" and q["online"] is True for s, q in quotes_seen)

    # Dynamically add SOL
    watchlist.append("SOL")
    await asyncio.sleep(0.08)
    assert any(s == "SOL" and q["price"] == 56.78 and q["online"] is True for s, q in quotes_seen)
    assert any("SOL/USDT:USDT" in call for call in ws.watched_calls)

    # Dynamically remove ETH
    watchlist.remove("ETH")
    await asyncio.sleep(0.08)
    assert any("ETH/USDT:USDT" in call for call in ws.unwatched_calls)
    assert not errors_seen

    await market.close()
    await asyncio.wait_for(task, timeout=1.0)
    assert rest.closed and ws.closed


@pytest.mark.asyncio
async def test_market_ws_failure_rest_fallback_and_offline_recovery() -> None:
    rest = FakeRestExchange()
    ws = FakeWsExchange()
    market = Market(
        rest_exchange=rest,
        ws_exchange=ws,
        rest_min_interval_s=0.0,
        ws_watch_timeout_s=0.1,
        rest_poll_interval_s=0.05,
        watchlist_poll_interval_s=0.02,
    )

    watchlist = ["BTC"]
    quotes_seen: list[tuple[str, dict[str, Any]]] = []
    errors_seen: list[str] = []

    task = asyncio.create_task(
        market.run(
            symbols=lambda: list(watchlist),
            on_markets=lambda _: None,
            on_quote=lambda s, q: quotes_seen.append((s, q)),
            on_error=lambda e: errors_seen.append(e),
        )
    )

    # 1. WS throws NetworkError -> falls back to REST while remaining online
    await ws.queue.put(ccxt.NetworkError("ws reset"))
    await asyncio.sleep(0.1)
    assert any("falling back to REST" in e for e in errors_seen)
    assert rest.ticker_calls >= 2
    assert quotes_seen[-1][1]["online"] is True
    last_good = dict(quotes_seen[-1][1])

    # 2. Both REST and WS fail -> offline quote retains last price/change/at with online=False + actionable error
    rest.fail_tickers = ccxt.RequestTimeout("timed out")
    await asyncio.sleep(0.12)
    assert market.online is False
    offline_quotes = [q for s, q in quotes_seen if s == "BTC" and q["online"] is False]
    assert offline_quotes
    assert offline_quotes[-1] == {
        "price": last_good["price"],
        "change": last_good["change"],
        "at": last_good["at"],
        "online": False,
    }
    assert any("timed out" in e.lower() for e in errors_seen)

    # 3. Recovery restores online=True
    rest.fail_tickers = None
    rest.ticker_prices["BTC/USDT:USDT"] = 47000.0
    rest.now_ms_value += 5000
    async with asyncio.timeout(6):
        while not market.online:
            await asyncio.sleep(0.05)
    assert any(q["price"] == 47000.0 and q["online"] is True for _, q in quotes_seen)
    assert market.online is True

    await market.close()
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.asyncio
async def test_market_ws_timeout_triggers_rest_fallback() -> None:
    rest = FakeRestExchange()
    ws = FakeWsExchange()
    market = Market(
        rest_exchange=rest,
        ws_exchange=ws,
        rest_min_interval_s=0.0,
        ws_watch_timeout_s=0.1,
        rest_poll_interval_s=0.05,
        watchlist_poll_interval_s=0.02,
    )
    errors_seen: list[str] = []
    task = asyncio.create_task(
        market.run(
            symbols=lambda: ["BTC"],
            on_markets=lambda _: None,
            on_quote=lambda _, __: None,
            on_error=lambda e: errors_seen.append(e),
        )
    )
    await asyncio.sleep(0.22)
    assert any("timed out" in e.lower() and "rest" in e.lower() for e in errors_seen)
    assert rest.ticker_calls >= 2
    await market.close()
    await asyncio.wait_for(task, timeout=1.0)


def test_market_proxy_detection_and_ccxt_config(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    ):
        monkeypatch.delenv(var, raising=False)

    assert _detect_proxy(None, "www.okx.com") is None
    assert _build_proxy_config(None, include_ws=True) == {"aiohttp_trust_env": False}

    monkeypatch.setenv("HTTPS_PROXY", "http://localhost:7890")
    assert _detect_proxy(None, "www.okx.com") == "http://localhost:7890"
    assert _build_proxy_config("http://localhost:7890", include_ws=True) == {
        "aiohttp_trust_env": False,
        "httpsProxy": "http://localhost:7890",
        "wssProxy": "http://localhost:7890",
    }

    monkeypatch.setenv("NO_PROXY", "www.okx.com,localhost")
    assert _detect_proxy(None, "www.okx.com") is None

    socks_cfg = _build_proxy_config("socks5://127.0.0.1:1080", include_ws=True)
    assert socks_cfg == {
        "aiohttp_trust_env": False,
        "socksProxy": "socks5://127.0.0.1:1080",
        "wsSocksProxy": "socks5://127.0.0.1:1080",
    }


@pytest.mark.asyncio
async def test_market_shared_rate_limit_concurrency_and_backoff() -> None:
    bars = _make_bars(BASE_MS, 20)
    rest = FakeRestExchange(bars_by_symbol={"BTC/USDT:USDT": bars})
    market = Market(
        rest_exchange=rest,
        rest_min_interval_s=0.03,
        max_concurrency=2,
    )
    await asyncio.gather(*[market.fetch_ohlcv("BTC", since=BASE_MS, limit=10) for _ in range(6)])
    assert rest.max_in_flight <= 2
    diffs = [b - a for a, b in zip(rest.call_times, rest.call_times[1:], strict=False)]
    assert all(d >= 0.02 for d in diffs)

    # 429 triggers shared cooldown backoff
    rest_429 = FakeRestExchange(
        bars_by_symbol={"BTC/USDT:USDT": bars},
        ohlcv_errors=[ccxt.RateLimitExceeded("429")],
    )
    market_429 = Market(rest_exchange=rest_429, rest_min_interval_s=0.0, max_concurrency=2)
    with pytest.raises(ccxt.RateLimitExceeded):
        await market_429.fetch_ohlcv("BTC", since=BASE_MS, limit=5)
    t0 = asyncio.get_running_loop().time()
    await market_429.fetch_ohlcv("BTC", since=BASE_MS, limit=5)
    elapsed = asyncio.get_running_loop().time() - t0
    assert elapsed >= 1.5
    await market.close()
    await market_429.close()


@pytest.mark.asyncio
async def test_history_full_sync_exact_closed_candles_and_freqtrade_compat(tmp_path: Path) -> None:
    # 350 closed candles + 1 unclosed candle at current_open_ms + 1 unaligned + duplicate
    closed_bars = _make_bars(BASE_MS, 350)
    current_open_ms = BASE_MS + 350 * STEP_MS
    unclosed_bar = [float(current_open_ms), 99999.0, 99999.0, 99999.0, 99999.0, 1.0]
    unaligned_bar = [float(BASE_MS + 1234), 1.0, 2.0, 1.0, 2.0, 1.0]
    duplicate_bar = list(closed_bars[10])
    raw_bars = closed_bars + [duplicate_bar, unaligned_bar, unclosed_bar]

    rest = FakeRestExchange(
        bars_by_symbol={"BTC/USDT:USDT": raw_bars},
        now_ms=current_open_ms + 120_000,  # 2 minutes into the unclosed candle
        list_time_ms=BASE_MS,
    )
    market = Market(rest_exchange=rest, rest_min_interval_s=0.0)
    history = History(tmp_path, market, flush_every_pages=2)

    updates: list[float] = []
    await history.sync("BTC", updates.append, incremental=False)

    assert updates[0] == 0.0
    assert updates[-1] == 1.0
    assert all(0.0 <= a <= b <= 1.0 for a, b in zip(updates, updates[1:], strict=False))
    assert history.symbols() == ["BTC"]

    df = history.read("BTC")
    assert list(df.columns) == COLUMNS
    assert isinstance(df.index, pd.RangeIndex)
    assert len(df) == 350
    assert str(df["date"].dtype) == "datetime64[ns, UTC]"
    assert df["date"].is_monotonic_increasing
    assert df["date"].is_unique
    assert df["date"].iloc[0] == pd.Timestamp(BASE_MS, unit="ms", tz="UTC")
    assert df["date"].iloc[-1] == pd.Timestamp(BASE_MS + 349 * STEP_MS, unit="ms", tz="UTC")

    # Verify compatibility with candles.aggregate() and Freqtrade FeatherDataHandler
    agg_4h = aggregate(df, "4h")
    assert len(agg_4h) == 350 // 16
    handler = FeatherDataHandler(tmp_path)
    ft_df = handler.ohlcv_load("BTC/USDT:USDT", "15m", CandleType.FUTURES)
    assert len(ft_df) == 350

    await market.close()


@pytest.mark.asyncio
async def test_history_incremental_existing_only(tmp_path: Path) -> None:
    bars = _make_bars(BASE_MS, 250)
    rest = FakeRestExchange(
        bars_by_symbol={"BTC/USDT:USDT": bars, "SOL/USDT:USDT": bars},
        now_ms=BASE_MS + 240 * STEP_MS + 1000,
        list_time_ms=BASE_MS,
    )
    market = Market(rest_exchange=rest, rest_min_interval_s=0.0)
    history = History(tmp_path, market)

    # Non-existent cache -> incremental=True must NOT download full history
    sol_prog: list[float] = []
    await history.sync("SOL", sol_prog.append, incremental=True)
    assert sol_prog == [1.0]
    assert history.symbols() == []
    assert rest.ohlcv_calls == []

    # Sync BTC first up to 240 bars
    await history.sync("BTC", lambda _: None, incremental=False)
    assert len(history.read("BTC")) == 240

    # Advance clock by 10 closed bars -> incremental=True fetches only the top-up
    rest.ohlcv_calls.clear()
    rest.now_ms_value = BASE_MS + 250 * STEP_MS + 1000
    btc_prog: list[float] = []
    await history.sync("BTC", btc_prog.append, incremental=True)
    assert btc_prog[-1] == 1.0
    assert len(history.read("BTC")) == 250
    assert len(rest.ohlcv_calls) == 1
    assert rest.ohlcv_calls[0]["since"] == BASE_MS + 240 * STEP_MS

    await market.close()


@pytest.mark.asyncio
async def test_history_gap_repair_and_permanent_missing_slots(tmp_path: Path) -> None:
    # Exchange has 300 bars except a permanent 2-slot maintenance outage at indices 210..211
    # AND a 120-bar outage at indices 40..159 (multiple missing days).
    all_bars = _make_bars(BASE_MS, 300)
    exchange_bars = [b for idx, b in enumerate(all_bars) if idx not in (210, 211) and not (40 <= idx < 160)]
    rest = FakeRestExchange(
        bars_by_symbol={"BTC/USDT:USDT": exchange_bars},
        now_ms=BASE_MS + 300 * STEP_MS + 5000,
        list_time_ms=BASE_MS,
    )
    market = Market(rest_exchange=rest, rest_min_interval_s=0.0)
    history = History(tmp_path, market)

    # Full sync jumps the 120-bar outage and finishes cleanly despite permanent missing slots
    await history.sync("BTC", lambda _: None, incremental=False)
    df = history.read("BTC")
    assert len(df) == len(exchange_bars)

    # Simulate local file corruption / missing internal chunk (indices 180..199 removed locally)
    ts_ms = df["date"].astype("int64") // 1_000_000
    drop_start = BASE_MS + 180 * STEP_MS
    drop_end = BASE_MS + 199 * STEP_MS
    corrupted = df[(ts_ms < drop_start) | (ts_ms > drop_end)].reset_index(drop=True)
    corrupted.to_feather(tmp_path / "futures" / "BTC_USDT_USDT-15m-futures.feather")
    assert len(history.read("BTC")) == len(exchange_bars) - 20

    # Full sync repairs the 20 missing local bars without hanging on the permanent exchange gap
    await history.sync("BTC", lambda _: None, incremental=False)
    repaired = history.read("BTC")
    assert len(repaired) == len(exchange_bars)
    repaired_ts = set((repaired["date"].astype("int64") // 1_000_000).tolist())
    for idx in range(180, 200):
        assert BASE_MS + idx * STEP_MS in repaired_ts

    await market.close()


@pytest.mark.asyncio
async def test_history_cancellation_preserves_partial_resume_and_retry_delete(tmp_path: Path) -> None:
    bars = _make_bars(BASE_MS, 500)
    rest = FakeRestExchange(
        bars_by_symbol={"BTC/USDT:USDT": bars},
        now_ms=BASE_MS + 500 * STEP_MS + 1000,
        list_time_ms=BASE_MS,
    )
    market = Market(rest_exchange=rest, rest_min_interval_s=0.0)
    history = History(tmp_path, market, flush_every_pages=2, max_retries=2, retry_base_delay_s=0.01)

    progress_seen: list[float] = []
    sync_task = asyncio.create_task(history.sync("BTC", progress_seen.append, incremental=False))
    async with asyncio.timeout(4):
        while not any(0 < p < 1 for p in progress_seen):
            await asyncio.sleep(0.001)
    sync_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sync_task

    partial = history.read("BTC")
    assert 100 <= len(partial) < 500
    assert not list((tmp_path / "futures").glob(".*.tmp"))

    # Resume fills the remainder cleanly with zero duplicates
    await history.sync("BTC", progress_seen.append, incremental=False)
    full = history.read("BTC")
    assert len(full) == 500
    assert full["date"].is_unique
    assert progress_seen[-1] == 1.0

    # Transient errors during incremental sync retry and succeed
    rest.ohlcv_errors = [ccxt.RequestTimeout("blip 1"), ccxt.NetworkError("blip 2")]
    rest.now_ms_value += STEP_MS
    rest.bars_by_symbol["BTC/USDT:USDT"].extend(_make_bars(BASE_MS + 500 * STEP_MS, 1))
    await history.sync("BTC", lambda _: None, incremental=True)
    assert len(history.read("BTC")) == 501

    # Delete removes cache cleanly
    history.delete("BTC")
    assert history.symbols() == []
    assert history.read("BTC").empty
    assert list(history.read("BTC").columns) == COLUMNS

    await market.close()


@pytest.mark.asyncio
async def test_history_concurrent_syncs_nonblocking(tmp_path: Path) -> None:
    btc_bars = _make_bars(BASE_MS, 300)
    eth_bars = _make_bars(BASE_MS, 300, base_price=1400.0)
    rest = FakeRestExchange(
        bars_by_symbol={"BTC/USDT:USDT": btc_bars, "ETH/USDT:USDT": eth_bars},
        now_ms=BASE_MS + 300 * STEP_MS + 1000,
        list_time_ms=BASE_MS,
    )
    market = Market(rest_exchange=rest, rest_min_interval_s=0.01, max_concurrency=2)
    history = History(tmp_path, market)

    ticks = 0

    async def heartbeat() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    hb = asyncio.create_task(heartbeat())
    try:
        await asyncio.gather(
            history.sync("BTC", lambda _: None, incremental=False),
            history.sync("ETH", lambda _: None, incremental=False),
        )
    finally:
        hb.cancel()
        await asyncio.gather(hb, return_exceptions=True)

    assert rest.max_in_flight <= 2
    assert ticks >= 2
    assert history.symbols() == ["BTC", "ETH"]
    assert len(history.read("BTC")) == 300
    assert len(history.read("ETH")) == 300
    await market.close()
