"""Async Dual-Cache layer (Catalog Hydration + Safe Search/Summary Cache) with attributionToken hygiene.

Why strip `attributionToken` on shared cache hits?
  - `WriteUserEvent` validates only UTF-8 and length (returning HTTP 200 OK
    even on reused tokens), but reusing one cached `attributionToken` across N
    users silently overwrites N-1 users' clicks during backend training and
    analytics joins.
  - Safe boundary:
      1. Persist live catalog metadata (price, inventory, status) without short TTL
         (plus optional batched DB read-through on misses) using an atomic Redis Lua
         CAS script keyed on monotonic `updated_at`.
      2. Cache non-personalized AI summaries (`summary_ttl_seconds`) aggressively.
      3. Bypass shared search-response caching whenever `personalized=True`.
      4. Strip `attributionToken` on shared non-personalized cache hits while
         logging each visitor's genuine `userPseudoId`.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import time
from typing import Any, Awaitable, Callable, Literal, Protocol

logger = logging.getLogger(__name__)

# Atomic Redis Lua CAS script: only overwrites KEYS[1] if absent or incoming updated_at >= existing.
# ARGV[1] = serialized JSON payload, ARGV[2] = numeric updated_at (or "" if unversioned),
# ARGV[3] = optional TTL seconds (or "" for persistent key).
_LUA_MONOTONIC_CAS_SET = """
local current = redis.call('GET', KEYS[1])
local incoming_ts = tonumber(ARGV[2])
if current and incoming_ts then
  local ok, decoded = pcall(cjson.decode, current)
  if ok and decoded and decoded['updated_at'] ~= nil then
    local existing_ts = tonumber(decoded['updated_at'])
    if existing_ts and incoming_ts < existing_ts then
      return 0
    end
  end
end
local ttl = tonumber(ARGV[3])
if ttl and ttl > 0 then
  redis.call('SET', KEYS[1], ARGV[1], 'EX', ttl)
else
  redis.call('SET', KEYS[1], ARGV[1])
end
return 1
"""


class AsyncKeyValueCache(Protocol):
    """Non-blocking async cache interface compatible with `redis.asyncio.Redis`."""

    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, *, ex: int | None = None) -> bool: ...
    async def set_if_newer(
        self,
        key: str,
        value: str,
        *,
        updated_at: float | None,
        ex: int | None = None,
    ) -> Literal["written", "stale", "error"]: ...
    async def mget(self, keys: list[str]) -> list[str | None]: ...
    async def delete(self, key: str) -> bool: ...
    async def aclose(self) -> None: ...


class InMemoryTTLCache:
    """Async-safe local TTL cache with atomic CAS, bounded capacity, and expiry eviction."""

    def __init__(self, *, max_entries: int = 50_000) -> None:
        self._store: dict[str, tuple[str, float | None]] = {}
        self._max_entries = max_entries
        self._lock = asyncio.Lock()

    def _evict_expired_unlocked(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._store.items() if exp is not None and now > exp]
        for k in expired:
            self._store.pop(k, None)
        if len(self._store) > self._max_entries:
            overflow = len(self._store) - self._max_entries
            for k in list(self._store.keys())[:overflow]:
                self._store.pop(k, None)

    async def get(self, key: str) -> str | None:
        async with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            val, expires_at = item
            if expires_at is not None and time.monotonic() > expires_at:
                self._store.pop(key, None)
                return None
            return val

    async def set(self, key: str, value: str, *, ex: int | None = None) -> bool:
        now = time.monotonic()
        expires_at = None if ex is None else (now + ex)
        async with self._lock:
            self._store[key] = (value, expires_at)
            if len(self._store) > self._max_entries:
                self._evict_expired_unlocked(now)
        return True

    async def set_if_newer(
        self,
        key: str,
        value: str,
        *,
        updated_at: float | None,
        ex: int | None = None,
    ) -> Literal["written", "stale", "error"]:
        now = time.monotonic()
        expires_at = None if ex is None else (now + ex)
        async with self._lock:
            existing_item = self._store.get(key)
            if existing_item is not None and updated_at is not None:
                raw_existing, exp = existing_item
                if exp is None or now <= exp:
                    try:
                        existing_ts = json.loads(raw_existing).get("updated_at")
                        if existing_ts is not None and float(updated_at) < float(existing_ts):
                            return "stale"
                    except (ValueError, TypeError, json.JSONDecodeError):
                        pass
            self._store[key] = (value, expires_at)
            if len(self._store) > self._max_entries:
                self._evict_expired_unlocked(now)
            return "written"

    async def mget(self, keys: list[str]) -> list[str | None]:
        now = time.monotonic()
        async with self._lock:
            out: list[str | None] = []
            for key in keys:
                item = self._store.get(key)
                if item is None:
                    out.append(None)
                    continue
                val, expires_at = item
                if expires_at is not None and now > expires_at:
                    self._store.pop(key, None)
                    out.append(None)
                else:
                    out.append(val)
            return out

    async def delete(self, key: str) -> bool:
        async with self._lock:
            self._store.pop(key, None)
        return True

    async def aclose(self) -> None:
        return None


class AsyncRedisCache:
    """Thin adapter around `redis.asyncio.Redis` with socket timeouts, Lua CAS, and fail-open reads."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    @classmethod
    def from_url(
        cls,
        redis_url: str,
        *,
        socket_timeout: float = 1.5,
        socket_connect_timeout: float = 1.5,
    ) -> "AsyncRedisCache":
        import redis.asyncio as aioredis

        return cls(
            aioredis.from_url(
                redis_url,
                decode_responses=True,
                socket_timeout=socket_timeout,
                socket_connect_timeout=socket_connect_timeout,
            )
        )

    async def get(self, key: str) -> str | None:
        try:
            val = await self._redis.get(key)
            return None if val is None else str(val)
        except Exception as exc:  # noqa: BLE001 - fail-open on cache read outage
            logger.warning("Redis GET failed for %s (failing open): %s", key, exc)
            return None

    async def set(self, key: str, value: str, *, ex: int | None = None) -> bool:
        try:
            if ex is None:
                await self._redis.set(key, value)
            else:
                await self._redis.set(key, value, ex=ex)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis SET failed for %s: %s", key, exc)
            return False

    async def set_if_newer(
        self,
        key: str,
        value: str,
        *,
        updated_at: float | None,
        ex: int | None = None,
    ) -> Literal["written", "stale", "error"]:
        """Atomically upsert via Redis Lua script if incoming updated_at >= existing."""
        try:
            ts_arg = "" if updated_at is None else str(updated_at)
            ttl_arg = "" if ex is None else str(ex)
            res = await self._redis.eval(_LUA_MONOTONIC_CAS_SET, 1, key, value, ts_arg, ttl_arg)
            return "written" if int(res) == 1 else "stale"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis Lua CAS failed for %s: %s", key, exc)
            return "error"

    async def mget(self, keys: list[str]) -> list[str | None]:
        if not keys:
            return []
        try:
            vals = await self._redis.mget(keys)
            return [None if v is None else str(v) for v in vals]
        except Exception as exc:  # noqa: BLE001 - fail-open on read outage
            logger.warning("Redis MGET failed for %d keys (failing open): %s", len(keys), exc)
            return [None] * len(keys)

    async def delete(self, key: str) -> bool:
        try:
            await self._redis.delete(key)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis DELETE failed for %s: %s", key, exc)
            return False

    async def aclose(self) -> None:
        close_fn = getattr(self._redis, "aclose", None) or getattr(self._redis, "close", None)
        if close_fn is not None:
            res = close_fn()
            if asyncio.iscoroutine(res):
                await res


def strip_attribution_token(search_response: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a SearchResponse safe to serve from a shared cache."""
    sanitized = copy.deepcopy(search_response)
    sanitized.pop("attributionToken", None)
    return sanitized


def make_search_cache_key(route: str, params: dict[str, Any]) -> str:
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(f"{route}:{canonical}".encode("utf-8")).hexdigest()[:24]
    return f"agent_search:search:{digest}"


def make_summary_cache_key(params: dict[str, Any]) -> str:
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(f"summary:{canonical}".encode("utf-8")).hexdigest()[:24]
    return f"agent_search:summary:{digest}"


def make_catalog_key(doc_id: str) -> str:
    return f"catalog:live:{doc_id}"


def _safe_json_loads(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        logger.warning("Corrupt JSON entry encountered in cache; failing open as cache miss.")
        return None


CatalogReadThroughLoader = Callable[[list[str]], Awaitable[dict[str, dict[str, Any]]]]


class DualCacheStore:
    """Coordinates Plane 1 (Hot Catalog Hydration) and Plane 2 (Safe Search + Summary Cache)."""

    def __init__(
        self,
        backend: AsyncKeyValueCache,
        *,
        search_ttl_seconds: int = 60,
        summary_ttl_seconds: int = 300,
        catalog_ttl_seconds: int | None = None,
        catalog_loader: CatalogReadThroughLoader | None = None,
    ) -> None:
        self.backend = backend
        self.search_ttl_seconds = search_ttl_seconds
        self.summary_ttl_seconds = summary_ttl_seconds
        self.catalog_ttl_seconds = catalog_ttl_seconds
        self.catalog_loader = catalog_loader

    async def aclose(self) -> None:
        await self.backend.aclose()

    # --- Cache Plane 1: Volatile Catalog Metadata (Price, Inventory, Status) ---
    async def upsert_live_item(self, doc_id: str, live_state: dict[str, Any]) -> bool:
        """Atomically upsert live state using monotonic `updated_at` CAS (Redis Lua / lock).

        Returns True iff written; returns False on stale out-of-order version OR cache write error
        so CDC workers never falsely ack a dropped Plane 1 write.
        """
        key = make_catalog_key(doc_id)
        incoming_ts = live_state.get("updated_at")
        ts_float = float(incoming_ts) if incoming_ts is not None else None
        status = await self.backend.set_if_newer(
            key,
            json.dumps(live_state, separators=(",", ":")),
            updated_at=ts_float,
            ex=self.catalog_ttl_seconds,
        )
        return status == "written"

    async def delete_live_item(self, doc_id: str) -> bool:
        """Remove a cancelled or deleted item from Plane 1 hydration cache."""
        return await self.backend.delete(make_catalog_key(doc_id))

    async def hydrate_ranked_ids(
        self,
        ranked_ids: list[str],
        *,
        drop_sold_out: bool = True,
    ) -> list[dict[str, Any]]:
        """Batch-hydrate ranked IDs via MGET (+ optional batched DB read-through on misses).

        Note: When `drop_sold_out=True` removes sold-out items from a page, the returned
        page may contain fewer than `pageSize` items (short-page shrinkage).
        """
        if not ranked_ids:
            return []
        keys = [make_catalog_key(doc_id) for doc_id in ranked_ids]
        raw_values = await self.backend.mget(keys)

        resolved: dict[str, dict[str, Any]] = {}
        missing_ids: list[str] = []
        for doc_id, raw in zip(ranked_ids, raw_values):
            parsed = _safe_json_loads(raw) if raw is not None else None
            if parsed is not None:
                resolved[doc_id] = parsed
            else:
                missing_ids.append(doc_id)

        if missing_ids and self.catalog_loader is not None:
            loaded = await self.catalog_loader(missing_ids)
            for doc_id, state in loaded.items():
                resolved[doc_id] = state
                await self.upsert_live_item(doc_id, state)

        hydrated: list[dict[str, Any]] = []
        for rank_idx, doc_id in enumerate(ranked_ids, start=1):
            live = resolved.get(doc_id, {"status": "unknown"})
            if drop_sold_out and live.get("status") == "sold_out":
                continue
            # Put canonical `id` and `rank` AFTER `**live` so untrusted cache payloads cannot overwrite them.
            hydrated.append({**live, "id": doc_id, "rank": rank_idx})
        return hydrated

    # --- Cache Plane 2: Safe Non-Personalized Search Response & AI Summary Cache ---
    async def get_cached_search(
        self,
        route: str,
        params: dict[str, Any],
        *,
        personalized: bool,
    ) -> dict[str, Any] | None:
        if personalized:
            return None
        raw = await self.backend.get(make_search_cache_key(route, params))
        if raw is None:
            return None
        parsed = _safe_json_loads(raw)
        return None if parsed is None else strip_attribution_token(parsed)

    async def put_cached_search(
        self,
        route: str,
        params: dict[str, Any],
        search_response: dict[str, Any],
        *,
        personalized: bool,
    ) -> bool:
        if personalized:
            return False
        safe_payload = strip_attribution_token(search_response)
        return await self.backend.set(
            make_search_cache_key(route, params),
            json.dumps(safe_payload, separators=(",", ":")),
            ex=self.search_ttl_seconds,
        )

    async def get_cached_summary(
        self,
        params: dict[str, Any],
        *,
        personalized: bool,
    ) -> dict[str, Any] | None:
        if personalized:
            return None
        raw = await self.backend.get(make_summary_cache_key(params))
        return None if raw is None else _safe_json_loads(raw)

    async def put_cached_summary(
        self,
        params: dict[str, Any],
        summary_payload: dict[str, Any],
        *,
        personalized: bool,
    ) -> bool:
        if personalized or not summary_payload:
            return False
        return await self.backend.set(
            make_summary_cache_key(params),
            json.dumps(summary_payload, separators=(",", ":")),
            ex=self.summary_ttl_seconds,
        )
