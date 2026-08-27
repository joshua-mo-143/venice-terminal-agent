from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from mcp.types import TextContent

_UNSAFE_NAME = re.compile(r"[^a-zA-Z0-9_-]+")

READ_ONLY_APIFY_TOOLS = frozenset(
    {
        "search-actors",
        "fetch-actor-details",
        "search-apify-docs",
        "fetch-apify-docs",
        "get-actor-output",
        "get-actor-run",
        "get-actor-run-list",
        "get-actor-log",
        "get-dataset",
        "get-dataset-items",
        "get-dataset-schema",
        "get-dataset-list",
        "get-key-value-store",
        "get-key-value-store-keys",
        "get-key-value-store-record",
        "get-key-value-store-list",
    }
)


def requires_confirmation(name: str) -> bool:
    """True for tools that can spend Apify compute, such as Actor runs."""

    normalized = name.strip().lower().replace("_", "-")
    return normalized not in READ_ONLY_APIFY_TOOLS


class ToolCatalog:
    """Maps Venice-safe function names back to MCP tool names."""

    def __init__(self, tools: Iterable[Any]) -> None:
        self.openai_tools: list[dict[str, Any]] = []
        self._mcp_names: dict[str, str] = {}
        used: set[str] = set()
        for tool in tools:
            raw_name = str(getattr(tool, "name", "") or "tool")
            safe_name = unique_name(sanitize_tool_name(raw_name), used)
            used.add(safe_name)
            self._mcp_names[safe_name] = raw_name
            self.openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": safe_name,
                        "description": str(getattr(tool, "description", "") or raw_name),
                        "parameters": tool_input_schema(tool),
                    },
                }
            )

    def mcp_name(self, venice_name: str) -> str:
        return self._mcp_names.get(venice_name, venice_name)

    def names(self) -> list[str]:
        return [item["function"]["name"] for item in self.openai_tools]


def sanitize_tool_name(name: str) -> str:
    cleaned = _UNSAFE_NAME.sub("-", name).strip("-_")
    if not cleaned:
        cleaned = "tool"
    if cleaned[0].isdigit():
        cleaned = f"tool-{cleaned}"
    return cleaned[:64]


def unique_name(name: str, used: set[str]) -> str:
    if name not in used:
        return name
    for index in range(2, 100):
        suffix = f"-{index}"
        candidate = f"{name[: 64 - len(suffix)]}{suffix}"
        if candidate not in used:
            return candidate
    raise ValueError(f"could not uniquify tool name {name!r}")


def tool_input_schema(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
    if isinstance(schema, Mapping):
        return dict(schema)
    if schema is None:
        return {"type": "object", "properties": {}}
    if hasattr(schema, "model_dump"):
        dumped = schema.model_dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    return {"type": "object", "properties": {}}


def parse_tool_arguments(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    parsed = json.loads(raw)
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed


def format_tool_result(result: Any, *, max_chars: int) -> str:
    if getattr(result, "structured_content", None) is not None:
        text = json.dumps(result.structured_content, ensure_ascii=False)
    else:
        parts: list[str] = []
        for block in getattr(result, "content", []) or []:
            if isinstance(block, TextContent):
                parts.append(block.text)
            elif hasattr(block, "text"):
                parts.append(str(block.text))
            else:
                parts.append(str(block))
        text = "\n".join(parts)
    if getattr(result, "is_error", False):
        text = json.dumps({"error": text}, ensure_ascii=False)
    return truncate_text(text, max_chars)


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return (
        f"{text[:max_chars]}\n\n[truncated {omitted} characters; "
        "use a follow-up tool call with filters, limit, or offset]"
    )
