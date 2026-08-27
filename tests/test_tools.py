from types import SimpleNamespace

from mcp.types import TextContent

from venice_terminal_agent.tools import (
    ToolCatalog,
    format_tool_result,
    parse_tool_arguments,
    requires_confirmation,
    sanitize_tool_name,
    truncate_text,
    unique_name,
)


def test_sanitize_actor_name() -> None:
    assert sanitize_tool_name("apify/rag-web-browser") == "apify-rag-web-browser"
    assert sanitize_tool_name("123start") == "tool-123start"
    assert sanitize_tool_name("@@@") == "tool"


def test_unique_name_adds_suffix() -> None:
    assert unique_name("search", {"search"}) == "search-2"


def test_catalog_maps_safe_names_back_to_mcp() -> None:
    tools = [
        SimpleNamespace(
            name="apify/rag-web-browser",
            description="Browse the web",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        )
    ]
    catalog = ToolCatalog(tools)
    assert catalog.openai_tools[0]["function"]["name"] == "apify-rag-web-browser"
    assert catalog.mcp_name("apify-rag-web-browser") == "apify/rag-web-browser"


def test_parse_and_truncate() -> None:
    assert parse_tool_arguments('{"q": "news"}') == {"q": "news"}
    assert parse_tool_arguments("") == {}
    assert truncate_text("abcd", 4) == "abcd"
    truncated = truncate_text("abcdefghij", 4)
    assert truncated.startswith("abcd")
    assert "truncated 6 characters" in truncated


def test_format_structured_and_error_results() -> None:
    ok = SimpleNamespace(structured_content={"items": [1]}, content=[], is_error=False)
    assert format_tool_result(ok, max_chars=100) == '{"items": [1]}'

    err = SimpleNamespace(
        structured_content=None,
        content=[TextContent(type="text", text="boom")],
        is_error=True,
    )
    assert format_tool_result(err, max_chars=100) == '{"error": "boom"}'


def test_paid_actor_tools_require_confirmation() -> None:
    assert requires_confirmation("search-actors") is False
    assert requires_confirmation("fetch-actor-details") is False
    assert requires_confirmation("call-actor") is True
    assert requires_confirmation("apify/rag-web-browser") is True
    assert requires_confirmation("apify-rag-web-browser") is True
