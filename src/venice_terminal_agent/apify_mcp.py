from __future__ import annotations

import json
from contextlib import AsyncExitStack
from typing import Any

import httpx2
from mcp import Client, StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from venice_terminal_agent.config import Settings, apify_http_url
from venice_terminal_agent.tools import ToolCatalog, format_tool_result, parse_tool_arguments


class ApifyMcp:
    """Connected Apify MCP session that Venice can call as tools."""

    def __init__(
        self,
        client: Client,
        catalog: ToolCatalog,
        *,
        max_result_chars: int,
        anonymous: bool,
    ) -> None:
        self._client = client
        self.catalog = catalog
        self._max_result_chars = max_result_chars
        self.anonymous = anonymous

    async def call_tool(self, venice_name: str, arguments: dict[str, Any]) -> str:
        mcp_name = self.catalog.mcp_name(venice_name)
        result = await self._client.call_tool(mcp_name, arguments)
        return format_tool_result(result, max_chars=self._max_result_chars)

    async def reload(self) -> ToolCatalog:
        self.catalog = await load_catalog(self._client)
        return self.catalog


async def load_catalog(client: Client) -> ToolCatalog:
    tools: list[Any] = []
    cursor: str | None = None
    while True:
        page = await client.list_tools(cursor=cursor)
        tools.extend(page.tools)
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    return ToolCatalog(tools)


class ApifyMcpSession:
    """Owns the MCP transport for the life of a terminal session."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._stack = AsyncExitStack()
        self.session: ApifyMcp | None = None

    async def __aenter__(self) -> ApifyMcp:
        try:
            settings = self._settings
            if settings.apify_mcp_transport == "stdio":
                client = await self._connect_stdio(settings)
            else:
                client = await self._connect_http(settings)
            catalog = await load_catalog(client)
            self.session = ApifyMcp(
                client,
                catalog,
                max_result_chars=settings.max_tool_result_chars,
                anonymous=not bool(settings.apify_token),
            )
            return self.session
        except BaseException:
            await self._stack.aclose()
            raise

    async def __aexit__(self, *exc: object) -> None:
        await self._stack.aclose()
        self.session = None

    async def _connect_http(self, settings: Settings) -> Client:
        headers: dict[str, str] = {}
        if settings.apify_token:
            headers["Authorization"] = f"Bearer {settings.apify_token}"
        http = await self._stack.enter_async_context(
            httpx2.AsyncClient(
                headers=headers,
                timeout=httpx2.Timeout(30.0, read=300.0),
                follow_redirects=True,
            )
        )
        transport = streamable_http_client(apify_http_url(settings), http_client=http)
        return await self._stack.enter_async_context(Client(transport))

    async def _connect_stdio(self, settings: Settings) -> Client:
        if not settings.apify_token:
            raise RuntimeError("APIFY_TOKEN is required for the local stdio Apify MCP server")
        args = ["-y", "@apify/actors-mcp-server"]
        if settings.apify_mcp_tools:
            args.extend(["--tools", settings.apify_mcp_tools])
        params = StdioServerParameters(
            command="npx",
            args=args,
            env={"APIFY_TOKEN": settings.apify_token},
        )
        return await self._stack.enter_async_context(Client(stdio_client(params)))


async def execute_venice_tool_call(
    session: ApifyMcp,
    *,
    name: str,
    arguments_json: str | None,
) -> str:
    try:
        arguments = parse_tool_arguments(arguments_json)
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        return json.dumps({"error": f"invalid arguments: {error}"}, ensure_ascii=False)
    try:
        return await session.call_tool(name, arguments)
    except Exception as error:  # noqa: BLE001 - tool failures belong in the conversation
        return json.dumps({"error": f"{type(error).__name__}: {error}"}, ensure_ascii=False)
