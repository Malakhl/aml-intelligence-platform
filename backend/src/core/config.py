"""Environment-driven application settings using Pydantic v2 BaseSettings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.exceptions import ConfigurationError
from domain.enums import LLMProviderKind


def _blank_to_none(value: Any) -> Any:
    """Convert empty or whitespace-only environment strings to None."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


class Settings(BaseSettings):
    """Typed environment-based platform configuration without hardcoded secrets or models."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # General runtime
    app_env: str = "development"
    log_level: str = "INFO"
    random_seed: int = Field(default=42, ge=0)

    # Project paths
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    data_raw_dir: Path = Path("data/raw")
    data_processed_dir: Path = Path("data/processed")
    data_artifacts_dir: Path = Path("data/artifacts")
    data_reports_dir: Path = Path("data/artifacts/reports")
    sqlite_db_path: Path = Path("data/db/aml_ops.db")
    # When false, the API refuses to start instead of adding columns to an existing database.
    db_auto_migrate: bool = False
    config_dir: Path = Path("config")
    paysim_raw_filename: str | None = None

    # Optional trusted SHA-256 checksums
    paysim_expected_sha256: str | None = None
    elliptic_features_expected_sha256: str | None = None
    elliptic_classes_expected_sha256: str | None = None
    elliptic_edgelist_expected_sha256: str | None = None

    # Neo4j (Docker Compose provisioned; credentials must come from environment)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str | None = None
    neo4j_password: SecretStr | None = None
    neo4j_database: str = "neo4j"
    neo4j_http_port: int = 7474
    neo4j_bolt_port: int = 7687
    neo4j_batch_size: int = Field(default=5000, ge=100, le=50000)
    ingest_paysim_profile: str = "test_plus_alerts"

    # Pattern Detector agent mode (deterministic default; ReAct is opt-in)
    pattern_agent_mode: Literal["deterministic", "react"] = "deterministic"
    pattern_agent_max_iterations: int = Field(default=5, ge=1, le=12)
    pattern_agent_deterministic_fallback: bool = True

    # SAR ReAct agent bounded budgets (opt-in; deterministic workflow remains default)
    sar_agent_max_total_iterations: int = Field(default=8, ge=1, le=24)
    sar_agent_max_iterations: int = Field(default=8, ge=1, le=24)
    sar_agent_max_retrieval_calls: int = Field(default=4, ge=0, le=24)
    sar_agent_max_validation_attempts: int = Field(default=3, ge=0, le=24)
    sar_agent_max_revisions: int = Field(default=2, ge=0, le=24)

    # LLM Providers (deterministic offline default; zero hardcoded keys or model names)
    llm_provider: LLMProviderKind = LLMProviderKind.DETERMINISTIC
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_timeout_seconds: int = Field(default=60, ge=1, le=600)

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str | None = None

    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None

    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_api_key: SecretStr | None = None
    gemini_model: str | None = None

    # Local Gemini budget, used only when LLM_PROVIDER=gemini. Provider limits can change;
    # keep these below the limits shown for your own project.
    gemini_max_requests_per_minute: int = Field(default=10, ge=1)
    gemini_max_requests_per_day: int = Field(default=400, ge=1)
    gemini_max_concurrency: int = Field(default=1, ge=1, le=16)
    gemini_max_wait_seconds: float = Field(default=60.0, ge=0.0, le=600.0)

    # When true, the LLM writes only a separate, validated narrative (one request in the
    # Supervisor) and the other agents run without it. The canonical report never changes.
    llm_narrative_enabled: bool = False

    # MLflow configuration (config-only in Phase 01; server provisioned in Phase 04/08)
    mlflow_tracking_uri: str = "sqlite:///data/db/mlflow.db"
    mlflow_experiment_paysim: str = "aml-paysim-experiments"
    mlflow_experiment_elliptic: str = "aml-elliptic-experiments"

    # Ground-truth isolation guard & API security settings
    enable_evaluation_label_endpoint: bool = False
    api_cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    api_auth_key: SecretStr | None = None

    @field_validator(
        "paysim_raw_filename",
        "paysim_expected_sha256",
        "elliptic_features_expected_sha256",
        "elliptic_classes_expected_sha256",
        "elliptic_edgelist_expected_sha256",
        "neo4j_user",
        "ollama_model",
        "openai_model",
        "gemini_model",
        mode="before",
    )
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> Any:
        return _blank_to_none(value)

    @field_validator("ingest_paysim_profile")
    @classmethod
    def validate_ingest_profile(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in {"dev_window", "test_plus_alerts", "full"}:
            raise ValueError(
                "ingest_paysim_profile must be one of {'dev_window', 'test_plus_alerts', 'full'}."
            )
        return cleaned

    @field_validator(
        "neo4j_password",
        "openai_api_key",
        "gemini_api_key",
        "api_auth_key",
        mode="before",
    )
    @classmethod
    def normalize_optional_secrets(cls, value: Any) -> Any:
        cleaned = _blank_to_none(value)
        if cleaned is None:
            return None
        return cleaned

    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [origin.strip() for origin in self.api_cors_origins.split(",") if origin.strip()]

    def resolve_path(self, path: Path) -> Path:
        """Resolve relative paths cleanly against project_root."""
        return path if path.is_absolute() else (self.project_root / path).resolve()

    def require_neo4j_credentials(self) -> tuple[str, str]:
        """Return validated Neo4j (user, password) or raise ConfigurationError."""
        if not self.neo4j_user or not self.neo4j_password:
            raise ConfigurationError(
                "NEO4J_USER and NEO4J_PASSWORD must be configured via environment variables or `.env`."
            )
        password = self.neo4j_password.get_secret_value().strip()
        if not password:
            raise ConfigurationError("NEO4J_PASSWORD cannot be empty.")
        return self.neo4j_user, password

    def load_yaml_config(self, filename: str) -> dict[str, Any]:
        """Load a YAML configuration file from config_dir."""
        target = self.resolve_path(self.config_dir) / filename
        if not target.exists():
            raise ConfigurationError(f"Configuration file not found: {target}")
        with target.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            raise ConfigurationError(f"Expected mapping in YAML config: {target}")
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
