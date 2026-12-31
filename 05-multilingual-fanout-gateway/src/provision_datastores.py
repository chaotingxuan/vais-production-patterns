"""Provision language-partitioned DataStores (v1beta) and a unified Multi-DataStore Engine (v1).

Key verified Discovery Engine API details encoded here:
  1. `DataStore.languageInfo` is a `v1beta`/`v1alpha`-only field (absent from stable `v1`).
     Therefore `CreateDataStore` calls target `/v1beta/`, while `CreateEngine` and `:search`
     remain on stable `/v1/`.
  2. `contentConfig` defaults to `NO_CONTENT` so structured catalog records such as
     `data/synthetic_catalog.jsonl` (which carry `structData` without a `content` blob)
     import cleanly. Pass `--content-config CONTENT_REQUIRED` for unstructured PDF/book
     libraries with `layoutBasedChunkingConfig`.
  3. English-only vs. multilingual embedding slot asymmetry: setting `languageCode="en"`
     assigns an English-only embedding slot, whereas non-English (`es`/`fr`/`de`/`zh`) and
     unset `languageInfo` use the multilingual embedding slot. When non-English users run
     Mode 2 cross-lingual discovery into `library-ds-en`, leave `library-ds-en` on the
     multilingual slot (`english_multilingual_embeddings=True`, default) or route English
     through a translated leg.
  4. Always poll every `CreateDataStore` Long-Running Operation (LRO) to `done: true`
     and verify `error` is absent before calling `CreateEngine`.

Usage:
    python -m src.provision_datastores --dry-run
    GCP_PROJECT_ID=my-project GCP_PROJECT_NUMBER=123456789012 python -m src.provision_datastores --apply
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from .config import GatewayConfig

VALID_CONTENT_CONFIGS = frozenset({"NO_CONTENT", "CONTENT_REQUIRED"})


def build_datastore_body(
    datastore_id: str,
    language_code: str,
    *,
    content_config: str = "NO_CONTENT",
    english_multilingual_embeddings: bool = True,
    chunk_size: int = 500,
    include_ancestor_headings: bool = True,
) -> dict[str, Any]:
    """Build a Discovery Engine v1beta DataStore creation payload.

    Args:
        datastore_id: Target DataStore ID.
        language_code: Partition language key (`en`, `es`, `fr`, `de`, `zh`, `other`).
        content_config: `NO_CONTENT` (structured JSONL like `data/synthetic_catalog.jsonl`)
            or `CONTENT_REQUIRED` (unstructured PDFs/books with layout chunking).
        english_multilingual_embeddings: If True (default), omits `languageInfo` on `"en"`
            so `library-ds-en` stays on the multilingual embedding slot and returns dense
            cross-lingual candidates when non-English users run Mode 2 Query B.
    """
    if content_config not in VALID_CONTENT_CONFIGS:
        raise ValueError(
            f"Unsupported content_config {content_config!r}; expected one of {sorted(VALID_CONTENT_CONFIGS)}."
        )

    body: dict[str, Any] = {
        "displayName": f"Global Library ({language_code.upper()})",
        "industryVertical": "GENERIC",
        "solutionTypes": ["SOLUTION_TYPE_SEARCH"],
        "contentConfig": content_config,
    }
    if content_config == "CONTENT_REQUIRED":
        body["documentProcessingConfig"] = {
            "chunkingConfig": {
                "layoutBasedChunkingConfig": {
                    "chunkSize": chunk_size,
                    "includeAncestorHeadings": include_ancestor_headings,
                }
            }
        }

    # Set v1beta languageInfo on dedicated non-English partitions (and on English ONLY if
    # English-only dense embeddings are acceptable for your cross-lingual traffic).
    if language_code != "other" and not (language_code == "en" and english_multilingual_embeddings):
        body["languageInfo"] = {"languageCode": language_code}
    return body


def build_engine_body(
    config: GatewayConfig,
    *,
    enable_llm_addon: bool = False,
) -> dict[str, Any]:
    """Build a Discovery Engine v1 Multi-DataStore Search Engine creation payload."""
    search_engine_config: dict[str, Any] = {
        "searchTier": "SEARCH_TIER_ENTERPRISE",
    }
    if enable_llm_addon:
        search_engine_config["searchAddOns"] = ["SEARCH_ADD_ON_LLM"]

    return {
        "displayName": "Global Multilingual Library Search Engine",
        "industryVertical": "GENERIC",
        "solutionType": "SOLUTION_TYPE_SEARCH",
        "dataStoreIds": list(config.language_datastores.values()),
        "searchEngineConfig": search_engine_config,
    }


def _poll_operation(
    client: Any,
    host: str,
    api_version: str,
    operation: dict[str, Any],
    headers: dict[str, str],
    *,
    poll_interval_seconds: float = 2.0,
    max_wait_seconds: float = 300.0,
) -> dict[str, Any]:
    """Poll a Discovery Engine Long-Running Operation until `done == True` and check errors."""
    op = dict(operation)
    deadline = time.monotonic() + max_wait_seconds
    while not op.get("done", False):
        op_name = op.get("name")
        if not op_name:
            raise RuntimeError(f"Operation payload missing 'name': {op}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for operation {op_name}")
        time.sleep(poll_interval_seconds)
        resp = client.get(f"https://{host}/{api_version}/{op_name}", headers=headers)
        resp.raise_for_status()
        op = resp.json()

    if "error" in op and op["error"]:
        raise RuntimeError(f"Discovery Engine operation {op.get('name')} failed: {op['error']}")
    return op


def provision(
    config: GatewayConfig,
    *,
    apply: bool,
    content_config: str = "NO_CONTENT",
    english_multilingual_embeddings: bool = True,
    enable_llm_addon: bool = False,
) -> list[dict[str, Any]]:
    """Print or apply the REST calls to provision per-language DataStores (v1beta) and Engine (v1)."""
    host = config.host
    v1beta_base = (
        f"https://{host}/v1beta/projects/{config.project_id}"
        f"/locations/{config.location}/collections/{config.collection_id}"
    )
    v1_base = (
        f"https://{host}/v1/projects/{config.project_id}"
        f"/locations/{config.location}/collections/{config.collection_id}"
    )

    plan: list[dict[str, Any]] = []
    for lang_key, ds_id in config.language_datastores.items():
        plan.append(
            {
                "step_type": "create_datastore",
                "api_version": "v1beta",  # Required because DataStore.languageInfo is v1beta-only
                "method": "POST",
                "url": f"{v1beta_base}/dataStores?dataStoreId={ds_id}",
                "body": build_datastore_body(
                    ds_id,
                    lang_key,
                    content_config=content_config,
                    english_multilingual_embeddings=english_multilingual_embeddings,
                ),
            }
        )
    plan.append(
        {
            "step_type": "create_engine",
            "api_version": "v1",
            "method": "POST",
            "url": f"{v1_base}/engines?engineId={config.engine_id}",
            "body": build_engine_body(config, enable_llm_addon=enable_llm_addon),
        }
    )

    if not apply:
        print(json.dumps(plan, indent=2))
        return plan

    import google.auth
    import google.auth.transport.requests
    import httpx

    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    credentials.refresh(google.auth.transport.requests.Request())
    headers = {
        "Authorization": f"Bearer {credentials.token}",
        "Content-Type": "application/json",
        "X-Goog-User-Project": config.project_id,
    }
    with httpx.Client(timeout=30.0) as client:
        for step in plan:
            resp = client.post(step["url"], json=step["body"], headers=headers)
            resp.raise_for_status()
            op = _poll_operation(client, host, step["api_version"], resp.json(), headers)
            print(f"Completed: {step['url']} -> op={op.get('name', 'inline')}")
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision language-partitioned Agent Search DataStores.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned REST calls without executing (default).")
    parser.add_argument("--apply", action="store_true", help="Execute REST calls against GCP and poll LROs.")
    parser.add_argument(
        "--content-config",
        choices=sorted(VALID_CONTENT_CONFIGS),
        default="NO_CONTENT",
        help="NO_CONTENT (structured JSONL default) or CONTENT_REQUIRED (unstructured PDFs with layout chunking).",
    )
    parser.add_argument(
        "--english-monolingual-slot",
        action="store_true",
        help="Set languageInfo='en' on library-ds-en (English-only embedding slot; disables non-EN->EN dense Mode 2 hits).",
    )
    parser.add_argument(
        "--enable-llm-addon",
        action="store_true",
        help="Attach SEARCH_ADD_ON_LLM on CreateEngine (omit if not serving AI Overviews).",
    )
    args = parser.parse_args()
    provision(
        GatewayConfig.from_env(),
        apply=args.apply and not args.dry_run,
        content_config=args.content_config,
        english_multilingual_embeddings=not args.english_monolingual_slot,
        enable_llm_addon=args.enable_llm_addon,
    )


if __name__ == "__main__":
    main()
