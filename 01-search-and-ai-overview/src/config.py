"""Environment-driven Discovery Engine v1 endpoints for Search, Answer, and StreamAnswer."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentSearchOverviewConfig:
    """Endpoint configuration for Google Cloud Agent Search + AI Overviews."""

    project_id: str
    location: str = "global"
    collection_id: str = "default_collection"
    engine_id: str = "enterprise-media-engine"
    serving_config_id: str = "default_search"
    timeout_seconds: float = 8.0

    @classmethod
    def from_env(cls) -> "AgentSearchOverviewConfig":
        return cls(
            project_id=os.environ.get("GCP_PROJECT_ID", "your-gcp-project-id"),
            location=os.environ.get("AGENT_SEARCH_LOCATION", "global"),
            collection_id=os.environ.get("AGENT_SEARCH_COLLECTION_ID", "default_collection"),
            engine_id=os.environ.get("AGENT_SEARCH_ENGINE_ID", "enterprise-media-engine"),
            serving_config_id=os.environ.get("AGENT_SEARCH_SERVING_CONFIG_ID", "default_search"),
            timeout_seconds=float(os.environ.get("AGENT_SEARCH_TIMEOUT_SECONDS", "8.0")),
        )

    @property
    def _host(self) -> str:
        return (
            "discoveryengine.googleapis.com"
            if self.location == "global"
            else f"{self.location}-discoveryengine.googleapis.com"
        )

    @property
    def serving_config_resource(self) -> str:
        return (
            f"projects/{self.project_id}/locations/{self.location}"
            f"/collections/{self.collection_id}/engines/{self.engine_id}"
            f"/servingConfigs/{self.serving_config_id}"
        )

    @property
    def auto_session_resource(self) -> str:
        """Special '-' session ID instructs Agent Search to mint a new persisted session."""
        return (
            f"projects/{self.project_id}/locations/{self.location}"
            f"/collections/{self.collection_id}/engines/{self.engine_id}"
            "/sessions/-"
        )

    @property
    def search_url(self) -> str:
        return f"https://{self._host}/v1/{self.serving_config_resource}:search"

    @property
    def answer_url(self) -> str:
        return f"https://{self._host}/v1/{self.serving_config_resource}:answer"

    @property
    def stream_answer_url(self) -> str:
        """ConversationalSearchService.StreamAnswerQuery REST verb (`:streamAnswer`)."""
        return f"https://{self._host}/v1/{self.serving_config_resource}:streamAnswer"
