"""Environment-driven Discovery Engine v1 ingestion & schema endpoints."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class IngestionConfig:
    """Configuration for Google Cloud Agent Search batch + streaming ingestion."""

    project_id: str
    location: str = "global"
    collection_id: str = "default_collection"
    datastore_id: str = "media-catalog-ds"
    branch_id: str = "default_branch"
    estimated_indexing_qps: float = 200.0  # Planning estimate for shared indexing drain rate
    timeout_seconds: float = 15.0

    @classmethod
    def from_env(cls) -> "IngestionConfig":
        return cls(
            project_id=os.environ.get("GCP_PROJECT_ID", "your-gcp-project-id"),
            location=os.environ.get("AGENT_SEARCH_LOCATION", "global"),
            collection_id=os.environ.get("AGENT_SEARCH_COLLECTION_ID", "default_collection"),
            datastore_id=os.environ.get("AGENT_SEARCH_DATASTORE_ID", "media-catalog-ds"),
            branch_id=os.environ.get("AGENT_SEARCH_BRANCH_ID", "default_branch"),
            estimated_indexing_qps=float(os.environ.get("AGENT_SEARCH_ESTIMATED_INDEXING_QPS", "200.0")),
            timeout_seconds=float(os.environ.get("AGENT_SEARCH_TIMEOUT_SECONDS", "15.0")),
        )

    @property
    def _host(self) -> str:
        return (
            "discoveryengine.googleapis.com"
            if self.location == "global"
            else f"{self.location}-discoveryengine.googleapis.com"
        )

    @property
    def datastore_resource(self) -> str:
        return (
            f"projects/{self.project_id}/locations/{self.location}"
            f"/collections/{self.collection_id}/dataStores/{self.datastore_id}"
        )

    @property
    def branch_resource(self) -> str:
        return f"{self.datastore_resource}/branches/{self.branch_id}"

    @property
    def import_documents_url(self) -> str:
        return f"https://{self._host}/v1/{self.branch_resource}/documents:import"

    @property
    def purge_documents_url(self) -> str:
        return f"https://{self._host}/v1/{self.branch_resource}/documents:purge"

    def document_url(self, doc_id: str) -> str:
        """Public v1 `UpdateDocument` (HTTP PATCH) / `DeleteDocument` (HTTP DELETE) resource URL."""
        return f"https://{self._host}/v1/{self.branch_resource}/documents/{doc_id}"

    def operation_url(self, operation_name: str) -> str:
        """Public v1 Long-Running Operation polling URL (e.g., PurgeDocuments / ImportDocuments)."""
        return f"https://{self._host}/v1/{operation_name}"

    @property
    def default_schema_url(self) -> str:
        return f"https://{self._host}/v1/{self.datastore_resource}/schemas/default_schema"

    @property
    def create_schema_url(self) -> str:
        return f"https://{self._host}/v1/{self.datastore_resource}/schemas?schemaId=default_schema"
