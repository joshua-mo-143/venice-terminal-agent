from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory, InMemoryHistory
from pydantic import ValidationError
from rich.prompt import Confirm

from venice_terminal_agent.agent import Agent
from venice_terminal_agent.apify_mcp import ApifyMcpSession
from venice_terminal_agent.config import Settings, load_settings
from venice_terminal_agent.render import (
    StreamPrinter,
    console,
    print_banner,
    print_error,
    print_info,
    print_tool_call,
)
from venice_terminal_agent.venice import VeniceClient, format_http_error

HELP = """\
Commands:
  /help     Show this help
  /tools    List Apify MCP tools
  /clear    Reset conversation history
  /reload   Refresh the Apify tool catalog
  /quit     Exit

Actor runs and other paid Apify tools ask for confirmation unless you pass --yes.
"""


def cli(
    prompt: Annotated[
        str | None,
        typer.Argument(help="Optional one-shot question. Omit for a REPL."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(help="Venice model ID. Default: function_calling_default."),
    ] = None,
    transport: Annotated[
        Literal["http", "stdio"] | None,
        typer.Option(help="Apify MCP transport: http or stdio."),
    ] = None,
    tools: Annotated[str | None, typer.Option(help="Apify MCP tools query, e.g. actors,docs.")] = None,
    max_rounds: Annotated[int | None, typer.Option(help="Maximum tool-calling rounds per question.")] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Auto-approve paid Apify tools such as Actor runs."),
    ] = False,
    save_history: Annotated[
        bool,
        typer.Option(help="Save REPL prompts to disk. Off by default."),
    ] = False,
) -> None:
    """Terminal agent using Venice AI and the Apify MCP server."""
    try:
        settings = load_settings(
            venice_model=model,
            apify_mcp_transport=transport,
            apify_mcp_tools=tools,
            max_rounds=max_rounds,
            auto_approve_tools=yes or None,
            save_history=save_history or None,
        )
    except ValidationError as error:
        print_error(_settings_error(error))
        raise typer.Exit(code=1) from error
    try:
        asyncio.run(_run(settings, prompt))
    except KeyboardInterrupt:
        console.print()
        raise typer.Exit(code=130) from None
    except Exception as error:
        print_error(format_http_error(error))
        raise typer.Exit(code=1) from error


async def _run(settings: Settings, prompt: str | None) -> None:
    venice = VeniceClient(settings)
    try:
        model_id = await venice.resolve_model()
        async with ApifyMcpSession(settings) as apify:
            agent = Agent(
                venice,
                apify,
                model=model_id,
                max_rounds=settings.max_rounds,
                on_tool=print_tool_call,
                approve_tool=_make_approver(settings.auto_approve_tools),
            )
            print_banner(model_id, apify.catalog.names(), anonymous=apify.anonymous)
            if prompt:
                await _ask(agent, prompt)
                return
            await _repl(agent, save_history=settings.save_history)
    finally:
        await venice.aclose()


async def _repl(agent: Agent, *, save_history: bool) -> None:
    session: PromptSession[str] = PromptSession(
        history=FileHistory(str(_history_path())) if save_history else InMemoryHistory(),
    )
    while True:
        try:
            line = await session.prompt_async("you › ")
        except EOFError:
            return
        except KeyboardInterrupt:
            console.print()
            continue
        text = line.strip()
        if not text:
            continue
        if text.startswith("/"):
            if await _handle_command(agent, text):
                return
            continue
        try:
            await _ask(agent, text)
        except KeyboardInterrupt:
            console.print()
            print_info("Cancelled.")
        except Exception as error:
            print_error(format_http_error(error))


async def _ask(agent: Agent, question: str) -> None:
    await agent.ask(question, on_text=StreamPrinter())
    console.print()


async def _handle_command(agent: Agent, text: str) -> bool:
    command = text.split(None, 1)[0].lower()
    if command in {"/quit", "/exit", "/q"}:
        return True
    if command == "/help":
        print_info(HELP)
        return False
    if command == "/clear":
        agent.clear()
        print_info("Conversation cleared.")
        return False
    if command == "/tools":
        names = agent.apify.catalog.names()
        print_info("\n".join(names) if names else "(no tools loaded)")
        return False
    if command == "/reload":
        catalog = await agent.apify.reload()
        print_info(f"Reloaded {len(catalog.names())} tools.")
        return False
    print_error(f"Unknown command: {command}. Try /help.")
    return False


def _make_approver(auto_approve: bool):
    def approve(name: str, arguments: str) -> bool:
        if auto_approve:
            return True
        if not sys.stdin.isatty():
            print_info(f"Skipped {name}: paid Apify tools need a TTY or --yes.")
            return False
        preview = arguments if len(arguments) <= 240 else f"{arguments[:240]}…"
        try:
            return Confirm.ask(
                f"Run Apify tool [bold]{name}[/bold]({preview})? This can spend compute",
                default=False,
            )
        except (KeyboardInterrupt, EOFError):
            console.print()
            return False

    return approve


def _history_path() -> Path:
    path = Path.home() / ".local" / "share" / "venice-terminal-agent" / "history"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    return path


def _settings_error(error: ValidationError) -> str:
    for item in error.errors():
        loc = ".".join(str(part) for part in item.get("loc", ()))
        if loc == "venice_api_key":
            return (
                "VENICE_API_KEY is missing. Copy .env.example to .env "
                "and add a key from https://venice.ai/settings/api"
            )
    return str(error)


def main() -> None:
    typer.run(cli)
