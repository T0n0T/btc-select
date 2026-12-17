"""Public OKX USDT perpetual swap market adapter using CCXT REST and CCXT Pro WebSockets."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
import inspect
import math
import os
import time
from typing import Any
import urllib.request

import ccxt
import ccxt.async_support as ccxt_async
import ccxt.pro as ccxt_pro


DEFAULT_HOSTNAME = "www.okx.com"
DEFAULT_WS_HOSTS = ("ws.okx.com", "wspap.okx.com")


def normalize_symbol(symbol: str) -> str:
    """Normalize plain ('btc'), unified ('BTC/USDT:USDT'), or OKX ('BTC-USDT-SWAP') symbols."""
    raw = (symbol or "").strip().upper()
    if not raw:
        raise ValueError("Symbol must be a non-empty string")
    if "/" in raw:
        return raw.split("/", 1)[0].strip()
    if raw.endswith("-USDT-SWAP"):
        return raw[: -len("-USDT-SWAP")].strip()
    if "-" in raw:
        return raw.split("-", 1)[0].strip()
    return raw


def _detect_proxy(explicit_proxy: str | None, host: str) -> str | None:
    """Resolve user-provided HTTP(S) or SOCKS proxy while honoring NO_PROXY."""
    if explicit_proxy is not None:
        cleaned = explicit_proxy.strip()
        return cleaned or None

    btc_proxy = os.environ.get("BTC_SELECT_PROXY")
    if btc_proxy and btc_proxy.strip():
        return btc_proxy.strip()

    try:
        if urllib.request.proxy_bypass(host):
            return None
    except Exception:
        pass

    for key in (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        value = os.environ.get(key)
        if value and value.strip():
            return value.strip()

    proxies = urllib.request.getproxies()
    for scheme in ("https", "http", "all"):
        value = proxies.get(scheme)
        if value and value.strip():
            return value.strip()
    return None


def _build_proxy_config(proxy_url: str | None, *, include_ws: bool) -> dict[str, Any]:
    """Build non-conflicting CCXT 4.5 proxy options for REST and WS clients."""
    config: dict[str, Any] = {"aiohttp_trust_env": False}
    if not proxy_url:
        return config
    lower = proxy_url.lower()
    if lower.startswith("socks"):
        config["socksProxy"] = proxy_url
        if include_ws:
            config["wsSocksProxy"] = proxy_url
    else:
        config["httpsProxy"] = proxy_url
        if include_ws:
            config["wssProxy"] = proxy_url
    return config


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _extract_usdt_swaps(
    raw_markets: dict[str, Any] | None,
) -> tuple[list[str], dict[str, str], dict[str, str], dict[str, dict[str, Any]]]:
    """Filter CCXT markets strictly to live public OKX linear USDT perpetual swaps."""
    plain_to_ccxt: dict[str, str] = {}
    ccxt_to_plain: dict[str, str] = {}
    meta: dict[str, dict[str, Any]] = {}

    for ccxt_symbol, entry in (raw_markets or {}).items():
        if not isinstance(entry, dict):
            continue
        is_swap = entry.get("swap") is True or entry.get("type") == "swap"
        if not is_swap or entry.get("linear") is not True:
            continue
        if entry.get("quote") != "USDT" or entry.get("settle") != "USDT":
            continue
        if entry.get("active") is False:
            continue
        info = entry.get("info") if isinstance(entry.get("info"), dict) else {}
        state = info.get("state")
        if state is not None and str(state).lower() != "live":
            continue
        base = str(entry.get("base") or "").strip().upper()
        if not base:
            continue

        existing = meta.get(base)
        if existing is not None and existing.get("id") == f"{base}-USDT-SWAP":
            continue

        resolved_symbol = str(entry.get("symbol") or ccxt_symbol)
        plain_to_ccxt[base] = resolved_symbol
        ccxt_to_plain[resolved_symbol] = base
        meta[base] = entry

    return sorted(plain_to_ccxt), plain_to_ccxt, ccxt_to_plain, meta


def _ticker_to_quote(ticker: dict[str, Any], *, now_ms: int) -> tuple[dict[str, Any], bool] | None:
    """Convert a CCXT ticker dict to {price, change, at, online} plus whether timestamp was explicit."""
    if not isinstance(ticker, dict):
        return None
    info = ticker.get("info") if isinstance(ticker.get("info"), dict) else {}

    price = _finite_float(ticker.get("last"))
    if price is None:
        price = _finite_float(ticker.get("close"))
    if price is None:
        price = _finite_float(info.get("last"))
    if price is None:
        bid = _finite_float(ticker.get("bid"))
        ask = _finite_float(ticker.get("ask"))
        if bid is not None and ask is not None:
            price = (bid + ask) / 2.0
    if price is None or price <= 0:
        return None

    pct = _finite_float(ticker.get("percentage"))
    if pct is None:
        open_px = _finite_float(ticker.get("open"))
        if open_px is None:
            open_px = _finite_float(info.get("open24h"))
        if open_px is None:
            open_px = _finite_float(info.get("sodUtc0"))
        if open_px is not None and open_px > 0:
            pct = ((price - open_px) / open_px) * 100.0
        else:
            pct = 0.0

    ts_raw = ticker.get("timestamp")
    if ts_raw is None:
        ts_raw = info.get("ts")
    explicit_ts = False
    at_ms = now_ms
    if ts_raw is not None:
        try:
            parsed_ts = int(float(ts_raw))
            if parsed_ts > 0:
                at_ms = parsed_ts
                explicit_ts = True
        except (TypeError, ValueError):
            pass

    quote = {
        "price": float(price),
        "change": float(pct),
        "at": int(at_ms),
        "online": True,
    }
    return quote, explicit_ts


async def _invoke(callback: Callable[..., Any], *args: Any) -> Any:
    result = callback(*args)
    if inspect.isawaitable(result):
        return await result
    return result


class SharedRateLimiter:
    """Bounded concurrency semaphore + paced request spacing + shared 429 cooldown."""

    def __init__(self, *, min_interval_s: float = 0.14, max_concurrency: int = 4) -> None:
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))
        self._lock = asyncio.Lock()
        self._next_ready = 0.0
        self._cooldown_until = 0.0

    async def wait_turn(self) -> None:
        while True:
            async with self._lock:
                loop = asyncio.get_running_loop()
                now = loop.time()
                ready_at = max(self._next_ready, self._cooldown_until)
                if now >= ready_at:
                    self._next_ready = now + self._min_interval_s
                    return
                slot_at = ready_at
                self._next_ready = slot_at + self._min_interval_s
                delay = slot_at - now
            await asyncio.sleep(delay)
            async with self._lock:
                now = asyncio.get_running_loop().time()
                if now >= self._cooldown_until:
                    return

    async def backoff(self, delay_s: float) -> None:
        delay = max(0.1, float(delay_s))
        async with self._lock:
            now = asyncio.get_running_loop().time()
            target = now + delay
            if target > self._cooldown_until:
                self._cooldown_until = target
            if target > self._next_ready:
                self._next_ready = target

    @asynccontextmanager
    async def slot(self):
        await self.wait_turn()
        async with self._semaphore:
            yield


class Market:
    """Public OKX USDT perpetual adapter with dynamic WS watch, REST fallback, and shared rate limit."""

    def __init__(
        self,
        *,
        request_timeout_ms: int = 30000,
        rest_min_interval_s: float = 0.14,
        max_concurrency: int = 4,
        ws_watch_timeout_s: float = 15.0,
        rest_poll_interval_s: float = 2.0,
        markets_refresh_interval_s: float = 300.0,
        watchlist_poll_interval_s: float = 0.25,
        hostname: str = DEFAULT_HOSTNAME,
        proxy: str | None = None,
        rest_exchange: Any = None,
        ws_exchange: Any = None,
    ) -> None:
        self._request_timeout_ms = max(500, int(request_timeout_ms))
        self._request_timeout_s = self._request_timeout_ms / 1000.0
        self._ws_watch_timeout_s = max(0.1, float(ws_watch_timeout_s))
        self._rest_poll_interval_s = max(0.05, float(rest_poll_interval_s))
        self._markets_refresh_interval_s = max(1.0, float(markets_refresh_interval_s))
        self._watchlist_poll_interval_s = max(0.02, float(watchlist_poll_interval_s))
        self._hostname = hostname
        self._explicit_proxy = proxy
        self._resolved_proxy: str | None = _detect_proxy(proxy, hostname)

        self._limiter = SharedRateLimiter(
            min_interval_s=rest_min_interval_s,
            max_concurrency=max_concurrency,
        )
        self._markets_lock = asyncio.Lock()
        self._close_event = asyncio.Event()
        self._closed = False

        self._rest = rest_exchange
        self._ws = ws_exchange
        self._owns_rest = rest_exchange is None
        self._owns_ws = ws_exchange is None

        self._markets: list[str] = []
        self._plain_to_ccxt: dict[str, str] = {}
        self._ccxt_to_plain: dict[str, str] = {}
        self._market_meta: dict[str, dict[str, Any]] = {}
        self._markets_loaded = False
        self._supports_watch_tickers = True

        self.online = True
        self.last_error: str | None = None

    def _base_exchange_config(self, *, include_ws: bool) -> dict[str, Any]:
        self._resolved_proxy = _detect_proxy(self._explicit_proxy, self._hostname)
        cfg: dict[str, Any] = {
            "enableRateLimit": True,
            "timeout": self._request_timeout_ms,
            "hostname": self._hostname,
            "options": {
                "defaultType": "swap",
                "fetchMarkets": {"types": ["swap"]},
            },
        }
        cfg.update(_build_proxy_config(self._resolved_proxy, include_ws=include_ws))
        return cfg

    def _get_rest(self) -> Any:
        if self._rest is None:
            self._rest = ccxt_async.okx(self._base_exchange_config(include_ws=False))
        return self._rest

    def _get_ws(self) -> Any:
        if self._ws is None:
            self._ws = ccxt_pro.okx(self._base_exchange_config(include_ws=True))
            if self._owns_rest and self._markets_loaded:
                self._ws.set_markets_from_exchange(self._rest)
        return self._ws

    @asynccontextmanager
    async def rest_slot(self):
        """Acquire the shared OKX REST rate-limit and concurrency slot."""
        async with self._limiter.slot():
            yield

    def now_ms(self) -> int:
        if self._rest is not None and hasattr(self._rest, "milliseconds"):
            try:
                return int(self._rest.milliseconds())
            except Exception:
                pass
        return int(time.time() * 1000)

    def resolve_symbol(self, symbol: str) -> str:
        """Convert plain symbol (e.g. 'BTC') to OKX USDT swap CCXT symbol ('BTC/USDT:USDT')."""
        plain = normalize_symbol(symbol)
        if plain in self._plain_to_ccxt:
            return self._plain_to_ccxt[plain]
        if self._markets_loaded and self._plain_to_ccxt:
            raise ValueError(f"Unknown or inactive OKX USDT perpetual symbol: {symbol}")
        return f"{plain}/USDT:USDT"

    def listing_time_ms(self, symbol: str) -> int | None:
        """Return contract listing epoch ms if known from OKX market metadata."""
        plain = normalize_symbol(symbol)
        entry = self._market_meta.get(plain)
        if not entry:
            return None
        info = entry.get("info") if isinstance(entry.get("info"), dict) else {}
        for raw in (info.get("listTime"), entry.get("created")):
            if raw is None or raw == "":
                continue
            try:
                ts = int(float(raw))
                if ts > 0:
                    return ts
            except (TypeError, ValueError):
                continue
        return None

    async def ensure_markets(self) -> list[str]:
        """Load OKX USDT swap markets once if not already loaded."""
        if self._markets_loaded and self._markets:
            return list(self._markets)
        return await self.fetch_markets(force=False)

    async def fetch_markets(self, *, force: bool = True) -> list[str]:
        """Load and cache active OKX linear USDT perpetual swap symbols."""
        async with self._markets_lock:
            if not force and self._markets_loaded and self._markets:
                return list(self._markets)
            rest = self._get_rest()
            async with self.rest_slot():
                try:
                    raw = await asyncio.wait_for(
                        rest.load_markets(reload=force),
                        timeout=self._request_timeout_s + 2.0,
                    )
                except (ccxt.RateLimitExceeded, ccxt.DDoSProtection):
                    await self._limiter.backoff(2.0)
                    raise
            if not isinstance(raw, dict) or not raw:
                raw = getattr(rest, "markets", None) or {}
            names, p2c, c2p, meta = _extract_usdt_swaps(raw)
            self._markets = names
            self._plain_to_ccxt = p2c
            self._ccxt_to_plain = c2p
            self._market_meta = meta
            self._markets_loaded = True
            return list(names)

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        *,
        since: int | None = None,
        limit: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> list[list[float]]:
        """Fetch public OHLCV bars for an OKX USDT swap under the shared rate limiter."""
        ccxt_symbol = self.resolve_symbol(symbol)
        rest = self._get_rest()
        async with self.rest_slot():
            try:
                rows = await asyncio.wait_for(
                    rest.fetch_ohlcv(
                        ccxt_symbol,
                        timeframe=timeframe,
                        since=since,
                        limit=limit,
                        params=params or {},
                    ),
                    timeout=self._request_timeout_s + 2.0,
                )
                return list(rows or [])
            except (ccxt.RateLimitExceeded, ccxt.DDoSProtection):
                await self._limiter.backoff(2.0)
                raise

    def _resolve_valid_symbols(self, watched: list[str]) -> tuple[list[str], list[str]]:
        ccxt_symbols: list[str] = []
        invalid: list[str] = []
        for sym in watched:
            try:
                ccxt_symbols.append(self.resolve_symbol(sym))
            except ValueError:
                invalid.append(sym)
        return ccxt_symbols, invalid

    async def _fetch_quotes_rest(self, watched: list[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
        ccxt_symbols, invalid = self._resolve_valid_symbols(watched)
        if not ccxt_symbols:
            return {}, invalid
        rest = self._get_rest()
        raw_tickers: dict[str, Any] = {}

        async with self.rest_slot():
            try:
                if len(ccxt_symbols) == 1 and hasattr(rest, "fetch_ticker"):
                    ccxt_sym = ccxt_symbols[0]
                    try:
                        raw_tickers = await asyncio.wait_for(
                            rest.fetch_tickers(ccxt_symbols, params={"instType": "SWAP"}),
                            timeout=self._request_timeout_s + 2.0,
                        )
                    except (ccxt.NotSupported, AttributeError):
                        single = await asyncio.wait_for(
                            rest.fetch_ticker(ccxt_sym),
                            timeout=self._request_timeout_s + 2.0,
                        )
                        if single:
                            raw_tickers = {ccxt_sym: single}
                else:
                    raw_tickers = await asyncio.wait_for(
                        rest.fetch_tickers(ccxt_symbols, params={"instType": "SWAP"}),
                        timeout=self._request_timeout_s + 2.0,
                    )
            except (ccxt.RateLimitExceeded, ccxt.DDoSProtection):
                await self._limiter.backoff(2.0)
                raise

        return self._normalize_tickers(raw_tickers, watched), invalid

    def _normalize_tickers(
        self,
        raw_tickers: dict[str, Any] | None,
        watched: list[str],
    ) -> dict[str, dict[str, Any]]:
        now = self.now_ms()
        watched_set = set(watched)
        result: dict[str, dict[str, Any]] = {}
        for key, ticker in (raw_tickers or {}).items():
            plain = self._ccxt_to_plain.get(key)
            if plain is None:
                try:
                    plain = normalize_symbol(str(ticker.get("symbol") or key))
                except ValueError:
                    continue
            if plain not in watched_set:
                continue
            parsed = _ticker_to_quote(ticker, now_ms=now)
            if parsed is not None:
                quote, _ = parsed
                result[plain] = quote
        return result

    def _format_error(self, stage: str, exc: BaseException) -> str:
        text = str(exc).strip()
        lower = text.lower()
        proxy_hint = " (using proxy)" if self._resolved_proxy else ""

        if (
            isinstance(exc, (ccxt.RateLimitExceeded, ccxt.DDoSProtection))
            or "429" in lower
            or "rate limit" in lower
        ):
            return f"OKX rate limit reached during {stage}; backing off shared requests before retrying."
        if (
            isinstance(exc, (asyncio.TimeoutError, TimeoutError, ccxt.RequestTimeout))
            or "timed out" in lower
            or "timeout" in lower
        ):
            return (
                f"OKX offline during {stage}: request timed out after {self._request_timeout_s:.1f}s{proxy_hint}. "
                "Check network or HTTP_PROXY/HTTPS_PROXY; retrying automatically."
            )
        if self._resolved_proxy and any(
            tok in lower
            for tok in ("proxy", "connect call failed", "connection refused", "cannot connect to host")
        ):
            return (
                f"OKX offline during {stage}: failed to reach proxy ({type(exc).__name__}). "
                "Verify proxy is running or unset proxy environment variables; retrying automatically."
            )
        if any(
            tok in lower
            for tok in (
                "name or service not known",
                "nodename",
                "temporary failure in name resolution",
                "getaddrinfo",
            )
        ):
            return (
                f"OKX offline during {stage}: DNS resolution failed for {self._hostname}. "
                "Check internet connection or proxy settings; retrying automatically."
            )
        return (
            f"OKX offline during {stage}: {text or type(exc).__name__}{proxy_hint}. "
            "Preserving last quotes and retrying automatically."
        )

    def _read_watchlist(self, symbols: Callable[[], list[str]]) -> list[str]:
        raw = symbols() or []
        ordered: list[str] = []
        seen: set[str] = set()
        for item in raw:
            try:
                plain = normalize_symbol(str(item))
            except ValueError:
                continue
            if plain not in seen:
                seen.add(plain)
                ordered.append(plain)
        return ordered

    async def _sleep_or_watch_change(
        self,
        delay_s: float,
        symbols: Callable[[], list[str]],
        current_watched: list[str],
    ) -> bool:
        """Sleep up to delay_s, returning early if closed or watchlist changes. Returns True if closed."""
        deadline = asyncio.get_running_loop().time() + max(0.0, delay_s)
        while not self._closed:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            step = min(self._watchlist_poll_interval_s, remaining)
            try:
                await asyncio.wait_for(self._close_event.wait(), timeout=step)
                return True
            except TimeoutError:
                pass
            if self._read_watchlist(symbols) != current_watched:
                return False
        return True

    async def _watch_ws_once(self, watched: list[str]) -> dict[str, Any]:
        ws = self._get_ws()
        ccxt_symbols, _ = self._resolve_valid_symbols(watched)
        if not ccxt_symbols:
            await asyncio.sleep(self._watchlist_poll_interval_s)
            return {}
        if self._supports_watch_tickers and hasattr(ws, "watch_tickers"):
            try:
                res = await ws.watch_tickers(ccxt_symbols)
                return dict(res or {})
            except ccxt.NotSupported:
                self._supports_watch_tickers = False

        if hasattr(ws, "watch_ticker"):
            if len(ccxt_symbols) == 1:
                ticker = await ws.watch_ticker(ccxt_symbols[0])
                return {ccxt_symbols[0]: ticker} if ticker else {}
            tasks = {asyncio.create_task(ws.watch_ticker(sym)): sym for sym in ccxt_symbols}
            try:
                done, pending = await asyncio.wait(tasks.keys(), return_when=asyncio.FIRST_COMPLETED)
                out: dict[str, Any] = {}
                for task in done:
                    res = task.result()
                    if res:
                        out[tasks[task]] = res
                return out
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks.keys(), return_exceptions=True)

        raise ccxt.NotSupported("WS ticker subscription is unavailable on this exchange client")

    async def _safe_unwatch(self, removed_plain: list[str]) -> None:
        if not removed_plain or self._ws is None:
            return
        if not hasattr(self._ws, "un_watch_tickers"):
            return
        clients = getattr(self._ws, "clients", None)
        if isinstance(clients, dict) and not any(not c.closed() for c in clients.values()):
            return
        ccxt_syms: list[str] = []
        for sym in removed_plain:
            try:
                ccxt_syms.append(self.resolve_symbol(sym))
            except ValueError:
                continue
        if not ccxt_syms:
            return
        try:
            await asyncio.wait_for(self._ws.un_watch_tickers(ccxt_syms), timeout=2.0)
        except Exception:
            pass

    async def run(
        self,
        symbols: Callable[[], list[str]],
        on_markets: Callable[[list[str]], None],
        on_quote: Callable[[str, dict], None],
        on_error: Callable[[str], None],
    ) -> None:
        """Continuously maintain OKX USDT swap markets and stream dynamic watchlist quotes."""
        last_markets_sent: list[str] | None = None
        next_markets_refresh = 0.0
        last_quotes: dict[str, dict[str, Any]] = {}
        last_emitted: dict[str, tuple[float, float, int, bool]] = {}
        prev_watched: list[str] = []

        mode = "ws"
        ws_retry_at = 0.0
        ws_backoff_s = 2.0
        offline_backoff_s = 2.0
        last_error_text: str | None = None
        last_error_at = -1e9

        async def emit_error(message: str) -> None:
            nonlocal last_error_text, last_error_at
            now = asyncio.get_running_loop().time()
            self.last_error = message
            if message != last_error_text or (now - last_error_at) >= 30.0:
                last_error_text = message
                last_error_at = now
                await _invoke(on_error, message)

        async def emit_quote(symbol: str, quote: dict[str, Any], *, force: bool = False) -> None:
            sig = (quote["price"], quote["change"], quote["at"], quote["online"])
            if quote["online"]:
                last_quotes[symbol] = dict(quote)
            if not force and last_emitted.get(symbol) == sig:
                return
            last_emitted[symbol] = sig
            await _invoke(on_quote, symbol, dict(quote))

        async def mark_offline(watched: list[str], stage: str, exc: BaseException) -> None:
            nonlocal offline_backoff_s
            self.online = False
            for sym in watched:
                cached = last_quotes.get(sym)
                if cached is not None:
                    offline_quote = {
                        "price": cached["price"],
                        "change": cached["change"],
                        "at": cached["at"],
                        "online": False,
                    }
                    await emit_quote(sym, offline_quote)
            await emit_error(self._format_error(stage, exc))
            offline_backoff_s = min(30.0, offline_backoff_s * 1.5)

        async def emit_live_quotes(quotes_map: dict[str, dict[str, Any]]) -> None:
            nonlocal offline_backoff_s, last_error_text
            if quotes_map:
                self.online = True
                self.last_error = None
                last_error_text = None
                offline_backoff_s = 2.0
            for sym, quote in quotes_map.items():
                await emit_quote(sym, quote)

        while not self._closed:
            loop_now = asyncio.get_running_loop().time()

            if not self._markets_loaded or loop_now >= next_markets_refresh:
                try:
                    markets = await self.fetch_markets(force=True)
                    next_markets_refresh = (
                        asyncio.get_running_loop().time() + self._markets_refresh_interval_s
                    )
                    if markets != last_markets_sent:
                        last_markets_sent = list(markets)
                        await _invoke(on_markets, list(markets))
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    next_markets_refresh = asyncio.get_running_loop().time() + min(15.0, offline_backoff_s)
                    await emit_error(self._format_error("loading markets", exc))

            watched = self._read_watchlist(symbols)
            removed = [sym for sym in prev_watched if sym not in watched]
            if removed:
                for sym in removed:
                    last_emitted.pop(sym, None)
                await self._safe_unwatch(removed)

            if not watched:
                prev_watched = []
                if await self._sleep_or_watch_change(self._watchlist_poll_interval_s, symbols, watched):
                    return
                continue

            added = [sym for sym in watched if sym not in prev_watched]
            prev_watched = list(watched)

            if added:
                try:
                    snapshot, invalid = await self._fetch_quotes_rest(watched)
                    for bad in invalid:
                        await emit_error(f"Symbol {bad} is not an active OKX USDT perpetual swap.")
                    await emit_live_quotes(snapshot)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await mark_offline(watched, "fetching initial REST snapshot", exc)

            loop_now = asyncio.get_running_loop().time()
            if mode == "ws" and loop_now >= ws_retry_at:
                ws_task = asyncio.create_task(self._watch_ws_once(watched))
                ws_deadline = loop_now + self._ws_watch_timeout_s
                watchlist_changed = False
                timed_out = False
                try:
                    while not ws_task.done():
                        if self._closed:
                            return
                        remaining = ws_deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            timed_out = True
                            break
                        step = min(self._watchlist_poll_interval_s, remaining)
                        close_wait = asyncio.create_task(self._close_event.wait())
                        try:
                            done, _ = await asyncio.wait(
                                {ws_task, close_wait},
                                timeout=step,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if close_wait in done or self._closed:
                                return
                        finally:
                            if not close_wait.done():
                                close_wait.cancel()
                                await asyncio.gather(close_wait, return_exceptions=True)

                        if self._read_watchlist(symbols) != watched:
                            watchlist_changed = True
                            break
                finally:
                    if not ws_task.done():
                        ws_task.cancel()
                        await asyncio.gather(ws_task, return_exceptions=True)
                    elif self._closed and not ws_task.cancelled():
                        ws_task.exception()

                if watchlist_changed:
                    continue

                if timed_out:
                    mode = "rest"
                    ws_retry_at = asyncio.get_running_loop().time() + ws_backoff_s
                    ws_backoff_s = min(60.0, ws_backoff_s * 2.0)
                    await emit_error(
                        f"OKX WebSocket feed timed out after {self._ws_watch_timeout_s:.1f}s; falling back to REST polling."
                    )
                    continue

                try:
                    raw_ws = ws_task.result()
                    parsed_ws = self._normalize_tickers(raw_ws, watched)
                    if parsed_ws:
                        ws_backoff_s = 2.0
                        await emit_live_quotes(parsed_ws)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    mode = "rest"
                    ws_retry_at = asyncio.get_running_loop().time() + ws_backoff_s
                    ws_backoff_s = min(60.0, ws_backoff_s * 2.0)
                    await emit_error(f"OKX WebSocket error ({exc}); falling back to REST polling.")
                continue

            # REST fallback polling
            try:
                rest_quotes, invalid = await self._fetch_quotes_rest(watched)
                for bad in invalid:
                    await emit_error(f"Symbol {bad} is not an active OKX USDT perpetual swap.")
                await emit_live_quotes(rest_quotes)
                delay = self._rest_poll_interval_s
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await mark_offline(watched, "REST fallback polling", exc)
                delay = offline_backoff_s

            if asyncio.get_running_loop().time() >= ws_retry_at:
                mode = "ws"

            if await self._sleep_or_watch_change(delay, symbols, watched):
                return

    async def close(self) -> None:
        """Close REST and WebSocket CCXT exchange sessions cleanly."""
        self._closed = True
        self._close_event.set()
        for attr, owns in (("_ws", self._owns_ws), ("_rest", self._owns_rest)):
            client = getattr(self, attr)
            if client is not None and hasattr(client, "close"):
                try:
                    await client.close()
                except Exception:
                    pass
                if owns:
                    setattr(self, attr, None)
