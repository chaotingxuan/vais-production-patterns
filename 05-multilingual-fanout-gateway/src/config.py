"""Configuration for the language-partitioned Multi-DataStore gateway."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field


DEFAULT_LANGUAGE_PARTITIONS: dict[str, str] = {
    "en": "library-ds-en",
    "es": "library-ds-es",
    "fr": "library-ds-fr",
    "de": "library-ds-de",
    "zh": "library-ds-zh",
    "other": "library-ds-other",
}


@dataclass(frozen=True)
class GatewayConfig:
    """Environment-driven settings for a Multi-DataStore Google Cloud Agent Search Engine.

    Note: Discovery Engine v1 `SearchRequest.dataStoreSpecs[].dataStore` strictly requires
    the numeric `project_number` (project ID strings are NOT supported in that field).
    """

    project_id: str
    project_number: str = "123456789012"
    location: str = "global"
    collection_id: str = "default_collection"
    engine_id: str = "global-library-engine"
    serving_config_id: str = "default_search"
    language_datastores: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_LANGUAGE_PARTITIONS)
    )
    fallback_partition_key: str = "other"
    timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        if not self.project_number.isdigit():
            raise ValueError(
                f"project_number must be a numeric GCP project number (got {self.project_number!r}); "
                "Discovery Engine v1 dataStoreSpecs[].dataStore does not accept project IDs."
            )

    @classmethod
    def from_env(cls) -> "GatewayConfig":
        project_id = os.environ.get("GCP_PROJECT_ID", "your-gcp-project-id")
        project_number = os.environ.get("GCP_PROJECT_NUMBER", "123456789012")
        return cls(
            project_id=project_id,
            project_number=project_number,
            location=os.environ.get("AGENT_SEARCH_LOCATION", "global"),
            collection_id=os.environ.get("AGENT_SEARCH_COLLECTION_ID", "default_collection"),
            engine_id=os.environ.get("AGENT_SEARCH_ENGINE_ID", "global-library-engine"),
            serving_config_id=os.environ.get("AGENT_SEARCH_SERVING_CONFIG_ID", "default_search"),
            timeout_seconds=float(os.environ.get("AGENT_SEARCH_TIMEOUT_SECONDS", "5.0")),
        )

    @property
    def host(self) -> str:
        return (
            "discoveryengine.googleapis.com"
            if self.location == "global"
            else f"{self.location}-discoveryengine.googleapis.com"
        )

    @property
    def search_url(self) -> str:
        return (
            f"https://{self.host}/v1/projects/{self.project_number}/locations/{self.location}"
            f"/collections/{self.collection_id}/engines/{self.engine_id}"
            f"/servingConfigs/{self.serving_config_id}:search"
        )

    def datastore_resource(self, datastore_id: str) -> str:
        """Return canonical resource path using numeric project_number (required by dataStoreSpecs)."""
        return (
            f"projects/{self.project_number}/locations/{self.location}"
            f"/collections/{self.collection_id}/dataStores/{datastore_id}"
        )

    def normalize_language(self, language_code: str) -> str:
        """Map locale strings such as 'es-MX', 'es_MX', or 'zh_CN' onto a configured partition."""
        base = re.split(r"[-_]", language_code.strip().lower())[0]
        if base in self.language_datastores and base != self.fallback_partition_key:
            return base
        return self.fallback_partition_key

    def primary_datastore_id(self, language_code: str) -> str:
        key = self.normalize_language(language_code)
        return self.language_datastores[key]

    def cross_lingual_datastore_ids(self, language_code: str) -> list[str]:
        """Return every configured DataStore outside the user's primary partition."""
        primary_id = self.primary_datastore_id(language_code)
        return [
            ds_id
            for ds_id in self.language_datastores.values()
            if ds_id != primary_id
        ]
