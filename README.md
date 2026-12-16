# Legion for Python

Legion is a Python runtime for AI agents that live inside your application and get things done by writing code.

You give an agent some of your classes as tools. When it gets a task, the agent reads the tools' source, writes a Python script, runs it in a sandbox, looks at the result and keeps going until the task is done. One step can loop and branch over your data instead of making an LLM round trip per tool call. [Anthropic on why code execution beats tool calling](https://www.anthropic.com/engineering/code-execution-with-mcp).

You can run an agent two ways:

- **In your app.** Your code hands the agent a task, and Legion calls the LLM, runs the code it writes and gives you the answer.
- **Over MCP.** Claude Code, Cursor or another MCP client connects to your app. Its model writes the code and Legion runs it in the agent's sandbox, so your app needs no API key.

Both share your tools, the sandbox, persistence and rate limits.

Legion isn't a coding agent - it won't edit your codebase. Use Claude Code or Codex for that.

## Installation

```sh
uv add "swmansion-legion[openai]"  # or: pip install "swmansion-legion[openai]"
export OPENAI_API_KEY=...          # the default model is openai:gpt-5.6-luna
```

The package is `swmansion-legion` on PyPI and imports as `legion`. Legion needs Python 3.11 or later. The extras are `openai` for the model provider, `mcp` for the MCP server and `postgres` for the Postgres store and rate limiter.

## Usage

### In your app

Wrap the code you want the agent to use in a tool:

```python
from legion import Agent, Tool, vault


class OrdersTool(Tool):
    def my_orders(self) -> list[dict]:
        "The signed-in customer's orders, newest first"
        return [
            {"id": order.id, "items": [item.name for item in order.items]}
            for order in orders.list(vault.get("current_user"))
        ]

    def track(self, order_id: int) -> str:
        "Carrier tracking status of one of the customer's orders"
        return orders.tracking(vault.get("current_user"), order_id)
```

Give the tool to an agent. The agent's docstring is its job description:

```python
class SupportAgent(Agent):
    "Helps a signed-in customer with their orders."

    tools = [OrdersTool]
```

Run it for the customer who's asking. Your tools find them in the vault:

```python
import legion

vault.put("current_user", user)

await legion.execute(SupportAgent, "Where's the hoodie I ordered last week?")
# => "It shipped on Monday and should arrive tomorrow."
```

To answer, the agent read the tool's source, then wrote and ran this script:

```python
result = "no hoodie in recent orders"
for order in OrdersTool.my_orders():
    if any("hoodie" in item.lower() for item in order["items"]):
        result = OrdersTool.track(order["id"])
        break
result
```

### Over MCP

Serve the same agent to MCP clients:

```python
# pip install "swmansion-legion[mcp]" uvicorn
from legion.mcp import MCPServer

server = MCPServer(SupportAgent, name="my_app", version="1.0.0")
app = server.streamable_http_app()  # an ASGI app; run it with: uvicorn my_app:app
```

Add `http://localhost:8000/mcp` to your client as an HTTP server. Its model gets two tools: `help` to read your tools' source, and `repl` to run Python in the agent's sandbox.

Before you expose it, add authorization. Until then, tools see no user and anyone who reaches the endpoint can run code in your sandbox. Pass a `token_verifier` to `streamable_http_app` and give `MCPServer` a `session` function that turns each caller into an agent id and a vault; the `legion.mcp` module documentation shows how.

## Features

- **Tools.** Any subclass of `Tool` is a tool. The agent reads its source and docstrings, so there's no schema to keep in sync. Every public method is callable and its result can reach the LLM, so keep each tool a small facade that returns plain data. Methods may be `async`; the agent's code can run several of those at once, up to 32 at a time.
- **Sandbox.** Agents write Python that runs in [Monty](https://github.com/pydantic/monty), an interpreter built for model-written code: it has no filesystem, network, environment or imports of your packages, and each evaluation runs in a worker process of its own with limits on time, memory and tool calls. Your tools are the only way out. It is a subset of Python - no class inheritance, generators or third-party packages - and the agent is told so. `legion.sandbox.Sandbox` is the interface for adding another language.
- **Authorization.** Tools read the current user from `legion.vault`, or from your own `contextvars`, and authorize each call themselves, as a request handler would. Generated code can't read or change either, so it can't act as someone else or get at credentials kept there. It still picks the arguments, so check them: `track(order_id)` above passes the user along so `orders.tracking` can refuse someone else's order.
- **Long-lived agents.** `legion.start` starts an agent that keeps its conversation across calls to `agent.call`. Agents are asyncio tasks that handle one request at a time; `agent.stop()` or an `idle_timeout` ends them.
- **Sub-agents.** With `AgentTool`, an agent's code hands subtasks to other agents, one at a time or in parallel. To split the work in your own code rather than leave it to the LLM, `legion.parallel` runs several agents at once and `legion.pipeline` feeds each agent's answer to the next. `HumanTool` lets an agent ask a person mid-run.
- **Persistence.** Conversations can be saved through a `Store` - in memory, or in Postgres with `legion.postgres.PostgresStore`, after `await legion.postgres.migrate(pool)` creates its table (`legion.postgres` says what the pool needs) - and `legion.resume` brings an agent back after a crash or deploy. Neither the vault nor rate-limit rules are saved, so pass `vault` and `rate_limit` to `resume` again. `legion.recover_interrupted` finishes the turns a crash cut short, from the last step when the store has `persistence_frequency="step"` and otherwise from the user's message, and its `start_options` function gives each recovered turn its vault.
- **Several processes.** A running agent lives in one process's memory, so send all requests for one `agent_id` to the same process: put a router that picks the worker by id in front of them, or run a single worker. `uvicorn --workers N` and gunicorn spread requests without looking at the id. Without that, `PostgresStore` fails a model turn that would overlap one in another process with `ClaimedElsewhere` instead of running it twice. Turns that don't overlap each save their own process's copy of the conversation, though, so one loses the other's answer, and evaluations, which MCP's `repl` runs, take no claim at all. With `PostgresStore`, `legion.recover_interrupted` skips the turns a live process is running, so every process of a rolling deploy can run it on boot; run it on a timer too, for turns a shutdown cuts short after that. `max_running_agents` caps each process, not the deploy.
- **Rate limiting.** Each user, IP or tenant gets caps on agents, tokens and code evaluations per time window, and on concurrent turns. A turn is checked before it runs, so a denied one never reaches the LLM. See `legion.rate_limiter`.
- **Guards and structured output.** An `eval_guard` vets generated code before it runs; `LLMGuard` writes one from a policy in plain language. An agent's `output_schema` makes its answer a JSON object of your shape.
- **Observability.** Legion emits [telemetry events](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/telemetry.py) for every turn, model request and evaluation, and ships a default logger: `legion.telemetry.attach_default_logger()`.

## Configuration

Defaults for all agents are set with `legion.configure`, each agent can override them in `config`, and `start` and `execute` take them as keyword arguments:

```python
legion.configure(model="openai:gpt-5.6-luna", max_iterations=10)


class QuickAgent(Agent):
    "Answers in a few steps."

    config = {"max_iterations": 5, "sandbox_timeout": 10}


await legion.execute(QuickAgent, "What is 6 * 7?", max_retries=1)
```

`model` is a `provider:model` string. `openai` and `ollama` are built in, both on the OpenAI SDK; register any OpenAI-compatible server, or a provider of your own, with `legion.llm.register`:

```python
from legion import llm
from legion.llm.openai import OpenAIProvider

llm.register("lmstudio", OpenAIProvider(base_url="http://localhost:1234/v1", api_key="-"))
```

See `legion.Config` for the other options, and `legion.Agent` for what an agent class can define, like `system_prompt` and `output_schema`.

Generated code makes at most 1,000 tool calls per execution; set `sandbox_max_tool_calls` to change that, or `None` to lift it. The process runs at most one evaluation per CPU at once, and one principal, such as an MCP caller, half of them. Those two caps belong to the whole process, so they are set with `legion.configure`, not per agent:

```python
legion.configure(max_concurrent_evaluations=16, max_evaluations_per_principal=4)
```

An evaluation waits for a slot within its `sandbox_timeout`, a sub-agent's runs on its parent's slot, and a slot stays taken until the tool calls made from it return. See `legion.evaluation_slots`.

## Development

```sh
uv sync --all-extras
uv run pytest              # offline; the Postgres tests need one on localhost and skip without it
uv run ruff check && uv run pyright
LEGION_LIVE_TESTS=1 uv run pytest -m live   # calls a real model, needs OPENAI_API_KEY
```

## Authors

Legion for Python is created by Software Mansion. It is the Python port of [Legion for Elixir](https://github.com/software-mansion/legion) and follows its design and concepts.

Since 2012 [Software Mansion](https://swmansion.com/?utm_source=git&utm_medium=readme&utm_campaign=legion-python) is a software agency with experience in building web and mobile apps as well as complex multimedia solutions. We are Core React Native Contributors, Elixir ecosystem experts, and live streaming and broadcasting technologies specialists. We can help you build your next dream product - [Hire us](https://swmansion.com/contact/projects).

Copyright 2026, [Software Mansion](https://swmansion.com/?utm_source=git&utm_medium=readme&utm_campaign=legion-python)

## License

MIT License - see [LICENSE](https://github.com/software-mansion-labs/legion-python/blob/main/LICENSE) for details.
