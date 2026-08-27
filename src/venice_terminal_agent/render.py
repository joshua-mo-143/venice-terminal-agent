from __future__ import annotations

from rich.console import Console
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
            "Type a question, or /help for commands. Paid Apify tools ask first.",
            border_style="blue",
        )
    )


def print_stream(text: str) -> None:
    console.print(text, end="", markup=False, highlight=False)


class StreamPrinter:
    """Prints a leading newline once, then streams tokens."""

    def __init__(self) -> None:
        self._started = False

    def __call__(self, text: str) -> None:
        if not self._started:
            console.print()
            self._started = True
        print_stream(text)


def print_tool_call(name: str, arguments: str) -> None:
    preview = arguments if len(arguments) <= 240 else f"{arguments[:240]}…"
    console.print(f"[dim]→ {name}({preview})[/dim]")


def print_info(text: str) -> None:
    console.print(f"[dim]{text}[/dim]")


def print_error(text: str) -> None:
    console.print(f"[red]{text}[/red]")
