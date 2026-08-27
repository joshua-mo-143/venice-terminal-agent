from types import SimpleNamespace

import pytest

from venice_terminal_agent.agent import Agent
from venice_terminal_agent.tools import ToolCatalog


class FakeVenice:
    def __init__(self, replies: list[object]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, object]] = []

    async def complete(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return self.replies.pop(0)


class FakeApify:
    def __init__(self, names: list[str] | None = None) -> None:
        tool_names = names or ["search-actors"]
        self.catalog = ToolCatalog(
            [
                SimpleNamespace(
                    name=name,
                    description=name,
                    input_schema={
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                    },
                )
                for name in tool_names
            ]
        )
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def call_tool(self, name: str, arguments: dict[str, object]) -> str:
        self.calls.append((name, arguments))
        return '{"actors": ["apify/rag-web-browser"]}'


def _tool_message(name: str, arguments: str) -> SimpleNamespace:
    call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name=name, arguments=arguments),
    )
    return SimpleNamespace(
        content=None,
        tool_calls=[call],
        model_dump=lambda exclude_unset=True, **_kwargs: {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        },
    )


def _text_message(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=content,
        tool_calls=None,
        model_dump=lambda exclude_unset=True, **_kwargs: {"role": "assistant", "content": content},
    )


@pytest.mark.asyncio
async def test_agent_runs_tool_then_answers() -> None:
    venice = FakeVenice(
        [
            _tool_message("search-actors", '{"query": "hacker news"}'),
            _text_message("Use apify/rag-web-browser."),
        ]
    )
    apify = FakeApify()
    agent = Agent(venice, apify, model="test-model", max_rounds=4)

    answer = await agent.ask("Find a scraper for Hacker News")

    assert answer == "Use apify/rag-web-browser."
    assert apify.calls == [("search-actors", {"query": "hacker news"})]
    roles = [message["role"] for message in agent.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert agent.messages[3]["tool_call_id"] == "call_1"


@pytest.mark.asyncio
async def test_invalid_tool_arguments_are_returned_to_the_model() -> None:
    venice = FakeVenice(
        [
            _tool_message("search-actors", "not-json"),
            _text_message("The tool arguments were invalid."),
        ]
    )
    apify = FakeApify()
    agent = Agent(venice, apify, model="test-model", max_rounds=4)

    answer = await agent.ask("search")

    assert "invalid" in answer.lower()
    assert apify.calls == []
    assert '"error"' in agent.messages[3]["content"]


@pytest.mark.asyncio
async def test_failed_turn_does_not_leave_a_partial_transcript() -> None:
    class BoomVenice:
        async def complete(self, **kwargs: object) -> object:
            raise RuntimeError("venice down")

    apify = FakeApify()
    agent = Agent(BoomVenice(), apify, model="test-model", max_rounds=4)

    with pytest.raises(RuntimeError, match="venice down"):
        await agent.ask("hello")

    assert [message["role"] for message in agent.messages] == ["system"]


@pytest.mark.asyncio
async def test_max_rounds_rolls_back_history() -> None:
    venice = FakeVenice(
        [_tool_message("search-actors", '{"query": "x"}') for _ in range(3)]
    )
    apify = FakeApify()
    agent = Agent(venice, apify, model="test-model", max_rounds=2)

    with pytest.raises(RuntimeError, match="No final answer"):
        await agent.ask("keep going")

    assert [message["role"] for message in agent.messages] == ["system"]


@pytest.mark.asyncio
async def test_read_only_tools_do_not_need_approval() -> None:
    venice = FakeVenice(
        [
            _tool_message("search-actors", '{"query": "x"}'),
            _text_message("done"),
        ]
    )
    apify = FakeApify()
    agent = Agent(
        venice,
        apify,
        model="test-model",
        max_rounds=4,
        approve_tool=lambda *_args: False,
    )

    await agent.ask("search")

    assert apify.calls == [("search-actors", {"query": "x"})]


@pytest.mark.asyncio
async def test_paid_tool_can_be_declined() -> None:
    venice = FakeVenice(
        [
            _tool_message("call-actor", '{"actor": "apify/rag-web-browser"}'),
            _text_message("Okay, I will not run it."),
        ]
    )
    apify = FakeApify(["call-actor"])
    agent = Agent(
        venice,
        apify,
        model="test-model",
        max_rounds=4,
        approve_tool=lambda *_args: False,
    )

    answer = await agent.ask("scrape it")

    assert answer == "Okay, I will not run it."
    assert apify.calls == []
    assert "declined" in agent.messages[3]["content"]
