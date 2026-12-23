import asyncio

import pytest

from btc_select.runtime.resources import TrainingResources


@pytest.mark.asyncio
async def test_resources_serialize_same_symbol_and_respect_total_threads():
    resources = TrainingResources(max_jobs=2, max_threads=2)
    entered = []
    release = asyncio.Event()

    async def job(symbol, threads):
        async with resources.acquire(symbol, threads) as assigned:
            entered.append((symbol, assigned))
            await release.wait()

    first = asyncio.create_task(job("BTC", 2))
    await asyncio.sleep(0.02)
    second = asyncio.create_task(job("BTC", 1))
    third = asyncio.create_task(job("ETH", 1))
    await asyncio.sleep(0.02)
    assert entered == [("BTC", resources.max_threads)]
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    await asyncio.sleep(0.02)
    assert len(entered) >= 2
    release.set()
    await asyncio.gather(second, third)
    assert resources.used_threads == 0
