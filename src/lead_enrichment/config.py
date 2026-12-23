"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class Settings(BaseSettings):
    """Runtime settings with safe defaults so Phase 1 runs without API keys."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_s: float = Field(default=60.0, ge=5.0, le=300.0)

    tavily_api_key: SecretStr | None = None
    enable_tavily: bool = False
    enable_langgraph: bool = False

    max_pages: int = Field(default=10, ge=1, le=100)
    max_crawl_depth: int = Field(default=2, ge=0, le=5)
    max_retries: int = Field(default=2, ge=0, le=10)
    max_concurrent_pages: int = Field(default=2, ge=1, le=10)
    navigation_timeout_ms: int = Field(default=30_000, ge=1_000, le=120_000)
    http_timeout_s: float = Field(default=15.0, ge=1.0, le=120.0)
    max_retry_after_s: float = Field(default=10.0, ge=0.0, le=60.0)
    user_agent: str = (
        "Mozilla/5.0 (compatible; LeadEnrichmentBot/0.2; "
        "+https://github.com/autonomous-lead-enrichment-agent)"
    )

    log_level: str = "INFO"
    output_dir: Path = Path("outputs")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in _VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(_VALID_LOG_LEVELS))
            raise ValueError(f"Unsupported log level '{value}'. Expected one of: {allowed}.")
        return normalized


def get_settings() -> Settings:
    """Create and return application settings."""
    return Settings()
