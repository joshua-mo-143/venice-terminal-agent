from venice_terminal_agent.config import (
    ANONYMOUS_APIFY_TOOLS,
    Settings,
    apify_http_url,
)


def _settings(**values: object) -> Settings:
    return Settings.model_validate(
        {
            "venice_api_key": "test",
            "apify_token": None,
            "apify_mcp_tools": None,
            **values,
        }
    )


def test_anonymous_url_adds_discovery_tools() -> None:
    url = apify_http_url(_settings())
    assert url.startswith("https://mcp.apify.com?")
    assert f"tools={ANONYMOUS_APIFY_TOOLS}" in url


def test_authenticated_url_has_no_default_tools() -> None:
    assert apify_http_url(_settings(apify_token="apify-token")) == "https://mcp.apify.com"


def test_explicit_tools_are_appended() -> None:
    settings = _settings(apify_token="apify-token", apify_mcp_tools="actors,docs")
    assert apify_http_url(settings) == "https://mcp.apify.com?tools=actors,docs"
