"""Stateless AEAD-encrypted HATEOAS pagination cursor codec for Google Cloud Agent Search.

Why wrap Agent Search `nextPageToken`?
  - Native Agent Search `nextPageToken` is an unsigned reversed-base64 offset with a
    72-hour TTL, zero parameter validation, and zero snapshot isolation.
  - Wrapping `nextPageToken` with AES-256-GCM using the full 32-byte SHA-256 digest of
    canonical query parameters (including `target_page` and `personalized`) as AEAD
    associated_data prevents tampering, cross-page replay, and personalized/shared flips.
  - Enforcing `max_reranked_offset` (observed defaults, subject to change: 400 Structured,
    120 Unstructured/Chunking, 300 Blended Multi-DataStore) prevents clients from crossing
    the Stage 2 neural reranking cliff.
  - Operational note: Rotate keys periodically (e.g., via a key-ID `kid` prefix) well
    before reaching NIST's 2^32 random 96-bit nonce limit per AES-GCM key.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def canonical_query_digest(params: dict[str, Any]) -> bytes:
    """Compute the full 32-byte SHA-256 digest of search parameters bound to a cursor."""
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).digest()


@dataclass(frozen=True)
class DecodedCursor:
    """Verified cursor extracted from `_search_token`."""

    agent_search_page_token: str
    target_page: int
    issued_at: int


class StatelessCursorCodec:
    """AES-256-GCM codec binding Agent Search `nextPageToken` to full SHA-256 AAD + page number."""

    def __init__(self, key_bytes: bytes, *, ttl_seconds: int = 70 * 3600) -> None:
        if len(key_bytes) != 32:
            raise ValueError("AES-256-GCM requires a 32-byte key.")
        self._aesgcm = AESGCM(key_bytes)
        self._ttl_seconds = ttl_seconds

    def encode(
        self,
        agent_search_page_token: str,
        bound_params: dict[str, Any],
        *,
        target_page: int,
        now_epoch: int | None = None,
    ) -> str:
        if target_page < 1:
            raise ValueError("target_page for a next-page cursor must be >= 1.")
        issued_at = int(time.time()) if now_epoch is None else now_epoch
        aad = canonical_query_digest({**bound_params, "target_page": target_page})
        payload = json.dumps(
            {"t": agent_search_page_token, "p": target_page, "i": issued_at},
            separators=(",", ":"),
        ).encode("utf-8")
        nonce = os.urandom(12)
        ciphertext = self._aesgcm.encrypt(nonce, payload, associated_data=aad)
        return base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii").rstrip("=")

    def decode_and_verify(
        self,
        encoded_cursor: str,
        bound_params: dict[str, Any],
        *,
        expected_page: int,
        now_epoch: int | None = None,
    ) -> DecodedCursor | None:
        """Verify integrity, parameter + page binding, and TTL. Returns None on mismatch/expiry."""
        if not encoded_cursor or expected_page < 1:
            return None
        try:
            padded = encoded_cursor + "=" * (-len(encoded_cursor) % 4)
            raw = base64.urlsafe_b64decode(padded.encode("ascii"))
            if len(raw) <= 12:
                return None
            nonce, ciphertext = raw[:12], raw[12:]
            aad = canonical_query_digest({**bound_params, "target_page": expected_page})
            plaintext = self._aesgcm.decrypt(nonce, ciphertext, associated_data=aad).decode("utf-8")
            parsed = json.loads(plaintext)
            raw_page_token = str(parsed["t"])
            target_page = int(parsed["p"])
            issued_at = int(parsed["i"])
        except (ValueError, KeyError, TypeError, InvalidTag):
            return None

        if target_page != expected_page or not raw_page_token:
            return None

        now = int(time.time()) if now_epoch is None else now_epoch
        if now - issued_at > self._ttl_seconds or issued_at > now + 60:
            return None

        return DecodedCursor(
            agent_search_page_token=raw_page_token,
            target_page=target_page,
            issued_at=issued_at,
        )


def resolve_pagination(
    *,
    page: int,
    size: int,
    encoded_cursor: str | None,
    bound_params: dict[str, Any],
    codec: StatelessCursorCodec,
    max_reranked_offset: int = 400,
    now_epoch: int | None = None,
) -> tuple[dict[str, Any], str]:
    """Return `(agent_search_pagination_fields, strategy_used)` while guarding the reranker cliff.

    Raises ValueError if the requested offset crosses `max_reranked_offset`.
    """
    if page < 0 or size < 1:
        raise ValueError("page must be >= 0 and size must be >= 1.")

    offset = page * size
    if offset >= max_reranked_offset:
        raise ValueError(
            f"Requested offset {offset} meets or exceeds max_reranked_offset "
            f"({max_reranked_offset}); refine filters instead of deep paging past the reranker cliff."
        )

    if encoded_cursor and page > 0:
        decoded = codec.decode_and_verify(
            encoded_cursor,
            bound_params,
            expected_page=page,
            now_epoch=now_epoch,
        )
        if decoded is not None and (decoded.target_page * size) < max_reranked_offset:
            return {"pageSize": size, "pageToken": decoded.agent_search_page_token}, "page_token"
        return {"pageSize": size, "offset": offset}, "offset_fallback_invalid_cursor"

    if offset > 0:
        return {"pageSize": size, "offset": offset}, "offset_direct"
    return {"pageSize": size}, "initial_page"
