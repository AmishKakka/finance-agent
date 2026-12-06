import asyncio

from finance_v2.cache import TtlCache


def test_fresh_stale_and_byte_budget():
    cache = TtlCache(max_entries=2, max_bytes=100, ttl_seconds=10)
    assert cache.store("a", {"n": 1}, now=0)
    hit = cache.lookup("a", now=5)
    assert hit.state == "FRESH"
    stale = cache.lookup("a", now=11)
    assert stale.state == "STALE"
    assert stale.value == {"n": 1}
    assert cache.store("too-big", {"blob": "x" * 500}, now=12) is False
    assert cache.rejected_oversize == 1
    assert cache.lookup("too-big", now=12).state == "MISS"


def test_lru_eviction_keeps_the_recent_key():
    cache = TtlCache(max_entries=2, max_bytes=10_000, ttl_seconds=100)
    cache.store("a", {"n": 1}, now=0)
    cache.store("b", {"n": 2}, now=1)
    cache.lookup("a", now=2)
    cache.store("c", {"n": 3}, now=3)
    assert cache.lookup("b", now=4).state == "MISS"
    assert cache.lookup("a", now=4).state == "FRESH"
    assert cache.evictions >= 1


def test_coalesce_shares_one_producer_and_serves_stale_on_failure():
    cache = TtlCache(max_entries=4, max_bytes=10_000, ttl_seconds=10)
    cache.store("k", {"n": 1}, now=0)
    calls = {"n": 0}

    async def boom():
        calls["n"] += 1
        raise RuntimeError("upstream")

    async def run():
        value, status = await cache.coalesce("k", boom, now=11)
        return value, status

    value, status = asyncio.run(run())
    assert status == "STALE_FALLBACK"
    assert value == {"n": 1}
    assert calls["n"] == 1

    async def produce():
        calls["n"] += 1
        await asyncio.sleep(0)
        return {"n": 2}

    async def concurrent():
        return await asyncio.gather(
            cache.coalesce("fresh", produce, now=20),
            cache.coalesce("fresh", produce, now=20),
        )

    results = asyncio.run(concurrent())
    statuses = {item[1] for item in results}
    assert calls["n"] == 2
    assert {item[0]["n"] for item in results} == {2}
    assert statuses == {"MISS", "COALESCED"}
