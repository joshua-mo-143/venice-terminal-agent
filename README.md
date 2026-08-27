# Venice terminal agent

Demo for a [Venice API](https://docs.venice.ai/overview/getting-started) tutorial: a command-line agent that reasons with Venice chat completions and acts through the [Apify MCP server](https://docs.apify.com/integrations/mcp).

It shows four Venice integration points you will want in a real agent:

1. OpenAI SDK against `https://api.venice.ai/api/v1`
2. Runtime model discovery via `GET /models/traits` (`function_calling_default`)
3. `venice_parameters` on chat completions
4. The function-calling loop: echo the assistant `tool_calls` turn (including `content: null` and any `reasoning_*` fields), run tools, send `role: tool` results back

## Setup

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/). A Venice API key is required. An Apify token is optional for Actor discovery and docs, and required to run Actors.

```bash
git clone https://github.com/joshua-mo-143/venice-terminal-agent.git
cd venice-terminal-agent
cp .env.example .env
```

Edit `.env` and set `VENICE_API_KEY` from [Venice API settings](https://venice.ai/settings/api). To run Actors, also set `APIFY_TOKEN` from [Apify Console](https://console.apify.com/settings/integrations).

```bash
uv sync
```

`--transport stdio` also needs Node.js so `npx` can launch `@apify/actors-mcp-server`.

## Usage

Interactive session:

```bash
uv run venice-agent
```

One-shot question:

```bash
uv run venice-agent "Find an Apify Actor that scrapes Hacker News and summarize how to call it"
```

Useful flags:

```bash
uv run venice-agent --yes
uv run venice-agent --save-history
uv run venice-agent --tools actors,docs,apify/rag-web-browser
uv run venice-agent --transport stdio
```

`--yes` auto-approves paid Apify tools such as Actor runs. Without it, those tools prompt first. Non-interactive runs without a TTY skip them unless you pass `--yes`.

Venice model IDs rotate. The default is `GET /models/traits` → `function_calling_default`. Only pass `--model` when you mean to pin one.

In the REPL:

- `/tools` lists the loaded Apify MCP tools
- `/clear` resets conversation history
- `/reload` refreshes the tool catalog
- `/quit` exits

REPL prompts stay in memory. Pass `--save-history` if you want them written to `~/.local/share/venice-terminal-agent/history`.

Without `APIFY_TOKEN`, the agent connects to the hosted server with the anonymous discovery and docs tools only (`search-actors`, `fetch-actor-details`, `search-apify-docs`, `fetch-apify-docs`).

This agent can spend Apify compute on your account. Start without `APIFY_TOKEN` if you only want search and docs, and leave `--yes` off until you intend to run Actors.

## How it works

1. Resolve a Venice model from `GET /models/traits` (`function_calling_default`) unless you pass `--model`.
2. Connect to Apify over Streamable HTTP at `https://mcp.apify.com` (or launch `@apify/actors-mcp-server` with `--transport stdio`).
3. Convert MCP tool schemas into Venice function tools.
4. Run the tool loop in `venice_terminal_agent/agent.py`: the model returns `tool_calls`, the agent executes them on Apify, and the results go back as `tool` messages until the model answers.

## Tests

```bash
uv run pytest
```
