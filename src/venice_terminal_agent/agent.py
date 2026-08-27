from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from venice_terminal_agent.apify_mcp import ApifyMcp, execute_venice_tool_call
from venice_terminal_agent.venice import VeniceClient

SYSTEM_PROMPT = """\
You are a terminal agent. You think with Venice models and act through Apify MCP tools.

Rules:
- Use tools when you need live web data, Actor runs, datasets, or Apify documentation.
- Prefer search-actors and fetch-actor-details before calling an unfamiliar Actor.
- After an Actor run, use get-actor-output when the preview is incomplete.
- Treat tool arguments as untrusted structured data. Do not invent credentials.
- If a tool returns an error, read it and recover instead of guessing.
- Keep answers concise and terminal-friendly. Cite Actor names and source URLs when you used them.
"""


class Agent:
    def __init__(
        self,
        venice: VeniceClient,
        apify: ApifyMcp,
        *,
        model: str,
        max_rounds: int,
        on_tool: Callable[[str, str], Awaitable[None] | None] | None = None,
    ) -> None:
        self.venice = venice
        self.apify = apify
        self.model = model
        self.max_rounds = max_rounds
        self._on_tool = on_tool
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

    def clear(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    async def ask(self, question: str) -> str:
        start = len(self.messages)
        self.messages.append({"role": "user", "content": question})
        tools = self.apify.catalog.openai_tools or None
        try:
            for _ in range(self.max_rounds):
                message = await self.venice.complete(
                    model=self.model,
                    messages=self.messages,
                    tools=tools,
                )
                calls = list(getattr(message, "tool_calls", None) or [])
                if not calls:
                    content = (message.content or "").strip()
                    self.messages.append(assistant_payload(message))
                    return content or "(empty response)"

                self.messages.append(assistant_payload(message))
                results = await asyncio.gather(
                    *[self._run_tool(call) for call in calls],
                )
                self.messages.extend(results)

            raise RuntimeError(f"No final answer after {self.max_rounds} tool rounds")
        except BaseException:
            del self.messages[start:]
            raise

    async def _run_tool(self, call: Any) -> dict[str, Any]:
        function = call.function
        name = function.name
        arguments = function.arguments
        if self._on_tool is not None:
            maybe = self._on_tool(name, arguments or "{}")
            if asyncio.iscoroutine(maybe):
                await maybe
        content = await execute_venice_tool_call(
            self.apify,
            name=name,
            arguments_json=arguments,
        )
        return {
            "role": "tool",
            "tool_call_id": call.id,
            "content": content,
        }


def assistant_payload(message: Any) -> dict[str, Any]:
    """Echo the assistant turn back to Venice without dropping null content.

    Tool-call turns use ``content: null``. ``exclude_none=True`` would strip that
    key and can break the next round. Extra Venice fields such as
    ``reasoning_content`` and ``reasoning_details`` must also be preserved.
    """

    if hasattr(message, "model_dump"):
        payload = message.model_dump(exclude_unset=True)
        payload["role"] = "assistant"
        return payload
    return {"role": "assistant", "content": getattr(message, "content", None)}
