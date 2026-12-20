"""Shared CPU and per-symbol admission, independent of training configuration."""

import asyncio
from contextlib import asynccontextmanager

import psutil


class TrainingResources:
    def __init__(self, *, max_jobs=2, max_threads=None):
        available = max(1, len(psutil.Process().cpu_affinity()) - 1)
        self.max_threads = min(max_threads or available, available)
        self.slots = asyncio.Semaphore(max_jobs)
        self.condition = asyncio.Condition()
        self.symbols = {}
        self.used_threads = 0

    @asynccontextmanager
    async def acquire(self, symbol, requested_threads):
        threads = min(max(1, int(requested_threads)), self.max_threads)
        async with self.symbols.setdefault(symbol, asyncio.Lock()), self.slots:
            async with self.condition:
                await self.condition.wait_for(lambda: self.used_threads + threads <= self.max_threads)
                self.used_threads += threads
            try:
                yield threads
            finally:
                async with self.condition:
                    self.used_threads -= threads
                    self.condition.notify_all()
