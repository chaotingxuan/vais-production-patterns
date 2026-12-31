"""Environment-driven configuration for the Google Cloud Agent Search Production Proxy."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass

_DEV_ONLY_FALLBACK_KEY = b"DEV_ONLY_UNSAFE_KEY_DO_NOT_USE!!"  # 32 bytes


@dataclass(frozen=True)
class ProxyConfig:
    """Runtime settings for the FastAPI search facade and dual-cache layer."""

    project_id: str
    location: str = "global"
    collection_id: str = "default_collection"
    engine_id: str = "marketplace-search-engine"
    serving_config_id: str = "default_search"
    # Required 32-byte AES-256-GCM key encoded in URL-safe base64.
    cursor_secret_b64: str = ""
    # Observed Stage 2 neural reranking cliff (subject to change):
    #   400 for Structured Search (default here), 120 for Unstructured/Chunking, 300 for Blended.
    max_reranked_offset: int = 400
    # Agent Search nextPageToken inner expiration is 72 hours; enforce a conservative margin.
    cursor_ttl_seconds: int = 70 * 3600
    search_cache_ttl_seconds: int = 60
    summary_cache_ttl_seconds: int = 300
    # Plane 1 catalog hydration stays persistent (None = no TTL) unless explicitly configured.
    catalog_cache_ttl_seconds: int | None = None
    redis_url: str | None = None
    timeout_seconds: float = 3.0

    @classmethod
    def from_env(cls, *, allow_dev_default_key: bool = False) -> "ProxyConfig":
        secret_b64 = os.environ.get("PROXY_CURSOR_SECRET_B64", "").strip()
        if not secret_b64:
            if allow_dev_default_key or os.environ.get("PROXY_ALLOW_DEV_KEY") == "1":
                secret_b64 = base64.urlsafe_b64encode(_DEV_ONLY_FALLBACK_KEY).decode("ascii")
            else:
                raise RuntimeError(
                    "PROXY_CURSOR_SECRET_B64 is required (32-byte URL-safe base64 AES-256-GCM key). "
                    "Generate one via: python3 -c 'import os,base64; print(base64.urlsafe_b64encode(os.urandom(32)).decode())'"
                )
        raw_catalog_ttl = os.environ.get("PROXY_CATALOG_CACHE_TTL", "").strip()
        catalog_ttl = int(raw_catalog_ttl) if raw_catalog_ttl else None

        return cls(
            project_id=os.environ.get("GCP_PROJECT_ID", "your-gcp-project-id"),
            location=os.environ.get("AGENT_SEARCH_LOCATION", "global"),
            collection_id=os.environ.get("AGENT_SEARCH_COLLECTION_ID", "default_collection"),
            engine_id=os.environ.get("AGENT_SEARCH_ENGINE_ID", "marketplace-search-engine"),
            serving_config_id=os.environ.get("AGENT_SEARCH_SERVING_CONFIG_ID", "default_search"),
            cursor_secret_b64=secret_b64,
            max_reranked_offset=int(os.environ.get("PROXY_MAX_OFFSET", "400")),
            search_cache_ttl_seconds=int(os.environ.get("PROXY_SEARCH_CACHE_TTL", "60")),
            summary_cache_ttl_seconds=int(os.environ.get("PROXY_SUMMARY_CACHE_TTL", "300")),
            catalog_cache_ttl_seconds=catalog_ttl,
            redis_url=os.environ.get("REDIS_URL") or None,
            timeout_seconds=float(os.environ.get("AGENT_SEARCH_TIMEOUT_SECONDS", "3.0")),
        )

    @property
    def search_url(self) -> str:
        host = (
            "discoveryengine.googleapis.com"
            if self.location == "global"
            else f"{self.location}-discoveryengine.googleapis.com"
        )
        return (
            f"https://{host}/v1/projects/{self.project_id}/locations/{self.location}"
            f"/collections/{self.collection_id}/engines/{self.engine_id}"
            f"/servingConfigs/{self.serving_config_id}:search"
        )

    @property
    def cursor_key_bytes(self) -> bytes:
        if not self.cursor_secret_b64:
            raise ValueError("PROXY_CURSOR_SECRET_B64 must be configured (32-byte AES-256 key).")
        raw = base64.urlsafe_b64decode(self.cursor_secret_b64.encode("ascii"))
        if len(raw) != 32:
            raise ValueError("PROXY_CURSOR_SECRET_B64 must decode to exactly 32 bytes (AES-256).")
        return raw
