from openai.types.chat import ChatCompletionMessage

from venice_terminal_agent.agent import assistant_payload
from venice_terminal_agent.venice import chat_request_kwargs


def test_assistant_payload_keeps_null_content_and_venice_extras() -> None:
    message = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search-actors", "arguments": "{}"},
                }
            ],
            "reasoning_content": "think",
            "reasoning_details": [
                {"type": "reasoning.encrypted", "thought_signature": "abc"}
            ],
        }
    )

    payload = assistant_payload(message)

    assert payload["content"] is None
    assert payload["tool_calls"][0]["id"] == "call_1"
    assert payload["reasoning_content"] == "think"
    assert payload["reasoning_details"][0]["thought_signature"] == "abc"
    assert "refusal" not in payload


def test_chat_kwargs_omit_tool_choice_without_tools() -> None:
    kwargs = chat_request_kwargs(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        temperature=0.2,
    )
    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs
    assert kwargs["extra_body"]["venice_parameters"]["include_venice_system_prompt"] is False


def test_chat_kwargs_include_tools_when_present() -> None:
    tools = [{"type": "function", "function": {"name": "search-actors", "parameters": {}}}]
    kwargs = chat_request_kwargs(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        temperature=0.2,
    )
    assert kwargs["tools"] == tools
    assert kwargs["tool_choice"] == "auto"
