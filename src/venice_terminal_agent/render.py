from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()


def print_banner(model: str, tool_names: list[str], *, anonymous: bool) -> None:
    tools = ", ".join(tool_names) if tool_names else "(none)"
    auth = "anonymous Apify tools only" if anonymous else "Apify authenticated"
    console.print(
        Panel(
            f"[bold]Venice terminal agent[/bold]\n"
            f"Model: [cyan]{model}[/cyan]\n"
            f"Apify: {auth}\n"
            f"Tools: {tools}\n\n"
            "Type a question, or /help for commands.",
            border_style="blue",
        )
    )


def print_answer(text: str) -> None:
    console.print()
    console.print(Markdown(text))
    console.print()


def print_tool_call(name: str, arguments: str) -> None:
    preview = arguments if len(arguments) <= 240 else f"{arguments[:240]}…"
    console.print(f"[dim]→ {name}({preview})[/dim]")


def print_info(text: str) -> None:
    console.print(f"[dim]{text}[/dim]")


def print_error(text: str) -> None:
    console.print(f"[red]{text}[/red]")
