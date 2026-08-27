from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ANONYMOUS_APIFY_TOOLS = (
    "search-actors,fetch-actor-details,search-apify-docs,fetch-apify-docs"
)
DEFAULT_VENICE_BASE_URL = "https://api.venice.ai/api/v1"
DEFAULT_APIFY_MCP_URL = "https://mcp.apify.com"


class Settings(BaseSettings):
    """Runtime settings loaded from the environment or a local `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    venice_api_key: str = Field(min_length=1)
    venice_base_url: str = DEFAULT_VENICE_BASE_URL
    venice_model: str | None = None
    venice_temperature: float = 0.2

    apify_token: str | None = None
    apify_mcp_url: str = DEFAULT_APIFY_MCP_URL
    apify_mcp_transport: Literal["http", "stdio"] = "http"
    apify_mcp_tools: str | None = None

    auto_approve_tools: bool = False
    save_history: bool = False
    max_rounds: int = Field(default=12, ge=1, le=40)
    max_tool_result_chars: int = Field(default=20_000, ge=1_000)


def load_settings(**overrides: object) -> Settings:
    """Load settings, applying explicit CLI overrides last."""

    values = {key: value for key, value in overrides.items() if value is not None}
    return Settings(**values)


def apify_http_url(settings: Settings) -> str:
    """Build the hosted Apify MCP URL, including tool selection."""

    base = settings.apify_mcp_url.rstrip("/")
    tools = settings.apify_mcp_tools
    if tools is None and not settings.apify_token:
        tools = ANONYMOUS_APIFY_TOOLS
    if tools:
        separator = "&" if "?" in base else "?"
        return f"{base}{separator}tools={tools}"
    return base
