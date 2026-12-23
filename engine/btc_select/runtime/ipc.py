"""Multiplex JSON Lines replies with unsolicited, coalesced desktop updates."""

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger("btc_select.runtime.ipc")


READS = {"candles", "model_metrics", "model_report", "signal_page", "strategy_meta"}
MAX_REQUESTS = 32
COALESCE_SECONDS = 0.15
HEARTBEAT_SECONDS = 10


def encode(message):
    return json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


async def serve_commands(app, source, stream):
    # A single writer prevents interleaved frames. Backpressure only suspends IPC
    # tasks, never the market loop. Freeze mutable patches before yielding.
    outgoing = asyncio.Queue(maxsize=MAX_REQUESTS)
    requests = set()
    loop = asyncio.get_running_loop()
    # Never queue control traffic behind Feather/SQLite reads, even on a host
    # whose default executor has very few workers.
    pipes = ThreadPoolExecutor(max_workers=2, thread_name_prefix="desktop-ipc")

    async def write():
        while True:
            try:
                line = await asyncio.wait_for(outgoing.get(), timeout=HEARTBEAT_SECONDS)
            except TimeoutError:
                # Only send heartbeats when there were no replies or updates.
                await loop.run_in_executor(pipes, stream.write, encode({"event": "heartbeat"}))
                continue
            try:
                await loop.run_in_executor(pipes, stream.write, line)
            finally:
                outgoing.task_done()

    async def publish():
        patch = app.changes()
        if patch:
            await outgoing.put(encode({"event": "patch", "data": patch}))

    async def updates():
        while True:
            await app.changed.wait()
            await asyncio.sleep(COALESCE_SECONDS)
            await publish()

    async def execute(msg):
        key = msg["id"]
        try:
            method = msg["method"]
            async with asyncio.timeout(40):
                result = await app.handle(method, msg.get("params", {}))
            reply = {"id": key, "result": result}
            if method in READS:
                raw = await asyncio.to_thread(encode, reply)
            else:
                # The Rust cache observes a mutation before its acknowledgement.
                await publish()
                raw = encode(reply)
        except Exception as exc:
            if msg.get("method") != "agent_request":
                log.warning("command %s failed: %s", msg.get("method"), exc)
            raw = encode({"id": key, "error": str(exc) or type(exc).__name__})
        await outgoing.put(raw)

    async def read():
        while line := await loop.run_in_executor(pipes, source.readline):
            try:
                msg = json.loads(line)
                if not isinstance(msg, dict) or not isinstance(msg.get("id"), int):
                    raise ValueError("无效的请求编号")
            except ValueError as exc:
                await outgoing.put(encode({"id": None, "error": str(exc)}))
                continue
            # Leave room for control commands even during a burst of chart reads.
            limit = MAX_REQUESTS - 4 if msg.get("method") in READS else MAX_REQUESTS
            if len(requests) >= limit:
                await outgoing.put(encode({"id": msg["id"], "error": "请求过多，请稍后重试"}))
                continue
            task = asyncio.create_task(execute(msg))
            requests.add(task)
            task.add_done_callback(requests.discard)
        await asyncio.gather(*requests)
        await outgoing.join()

    await outgoing.put(encode({"event": "initial", "data": app.changes(initial=True)}))
    workers = [asyncio.create_task(coro()) for coro in (read, write, updates)]
    try:
        done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        active = [*workers, *requests]
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)
        pipes.shutdown(wait=False, cancel_futures=True)
