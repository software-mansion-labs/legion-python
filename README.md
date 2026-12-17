# Legion for Python

[![Legion for Elixir](https://img.shields.io/badge/Elixir-6E7781?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjIyLjIgMCA4My41OSAxMjgiPjxwYXRoIGZpbGw9IiM4ODQ3YjkiIGQ9Ik04Ny44IDU4LjFjLTMtMi44LTYuNC01LjctMTAuNC04LjUtOS42LTYuOS0xNC4zLTE1LjItMTYuNi0yMi43IDAgMC0yLjcgNC41LTUuMSA5LjItMy45IDcuNi03LjYgMjAuMS02LjggMzAuMiAxLjIgMyAyLjYgNS4xIDQuMyA4LjMgMi40IDQuNiA1LjIgOC42IDguMSAxMnExLjQuMiAyLjguM2MxMi4xLjkgMjMuMi0zLjggMjctMTIuMyAzLjEtNy0zLjItMTYuNS0zLjItMTYuNSIvPjxwYXRoIGZpbGw9IiNiODhjZDkiIGQ9Ik0xMDUuNyA4NC42QzEwNCA0Ni4zIDY3LjcgNTIuNyA2Ny43IDBhNzkgNzkgMCAwIDAtOC4xIDUuOHMtMi4zIDkuNiAxLjIgMjEuMWMyLjMgNy41IDcuMSAxNS44IDE2LjYgMjIuNyA0IDIuOSA3LjQgNS43IDEwLjQgOC41IDE1IDE0LjIgMTggMjYuNSAxOCAyNi41Ii8%2BPHBhdGggZmlsbD0iIzZlMmU5ZSIgZD0iTTU5LjYgNS44cy05LjQgOC45LTE2LjQgMjUuNWE5MSA5MSAwIDAgMC0xLjkgNC44czEuMSAxNC4zIDcuNiAzMC4yYy0uOC0xMC4yIDIuOS0yMi43IDYuOC0zMC4yIDIuNC00LjcgNS4xLTkuMiA1LjEtOS4yLTMuNS0xMS41LTEuMi0yMS4xLTEuMi0yMS4xIi8%2BPHBhdGggZmlsbD0iI2I4OGNkOSIgZD0iTTU5LjYgNS44Yy0xMSA4LjktMTkuMSAyMC4zLTI0LjggMzEuOCAwIDAtMi4yIDEwLjkuOSAyNS42IDAgMCAuMy0xMi40IDUuNi0yNy4xYTkxIDkxIDAgMCAxIDEuOS00LjhjNy4xLTE2LjYgMTYuNC0yNS41IDE2LjQtMjUuNSIvPjxwYXRoIGZpbGw9IiM4ODQ3YjkiIGQ9Ik0zNC44IDM3LjZDMjUuNiA1NS44IDIyLjIgNzQuNCAyMi4yIDg0LjZjMCAwIDcuNyAxMi45IDI3LjkgMTcuMmE2MyA2MyAwIDAgMCA4IDEuMiA2OSA2OSAwIDAgMS0yLjYtMi43Yy0yLjQtMi41LTQuNS01LjMtNi41LTguMS01LjYtOC05LjMtMTYuMS0xMC40LTE4LjZhNyA3IDAgMCAxLS4zLS44Yy0xLjMtMy42LTItNi40LTIuNy05LjgtMy4xLTE0LjYtLjktMjUuNi0uOS0yNS42Ii8%2BPHBhdGggZmlsbD0iIzZlMmU5ZSIgZD0iTTc5LjcgMTAxLjRjMTguOS00LjcgMjYtMTYuOCAyNi0xNi44cy0zLTEyLjMtMTgtMjYuNWMwIDAgNi4zIDkuNSAzLjIgMTYuNS0zLjggOC42LTE0LjkgMTMuMi0yNyAxMi4zYTQyIDQyIDAgMCAxLTIuOC0uM2M1LjkgNi45IDEyLjQgMTEuNSAxOC41IDE0LjciLz48cGF0aCBmaWxsPSIjYjg4Y2Q5IiBkPSJNMTA1LjggODYuM2E2MyA2MyAwIDAgMC0uMS0xLjdzLTcuMiAxMi4xLTI2IDE2LjhjMTAuOSA1LjcgMjAgNi42IDIwIDYuNmE0MS41IDQxLjUgMCAwIDAgNi4xLTIxLjciLz48cGF0aCBmaWxsPSIjODg0N2I5IiBkPSJNNzkuNyAxMDEuNGMtNC41IDEuMS05LjcgMS44LTE1LjcgMS44YTcyIDcyIDAgMCAxLTUuOC0uMmMxNS41IDE0LjggMzEuNiAxNi4xIDMxLjYgMTYuMWE0MiA0MiAwIDAgMCA5LjktMTEuMXMtOS4xLS45LTIwLTYuNiIvPjxwYXRoIGZpbGw9IiNiODhjZDkiIGQ9Ik01OC4yIDEwM2E2MyA2MyAwIDAgMS04LTEuMmMuMiAxLjYuNSAzLjEuOCA0LjUgMyAxNC43IDEzLjEgMjEuNyAxMy4xIDIxLjdhNDEuNiA0MS42IDAgMCAwIDI1LjgtOC45cy0xNi4xLTEuMy0zMS42LTE2LjEiLz48cGF0aCBmaWxsPSIjYTA2NmNjIiBkPSJNMjIuMiA4Ni4zYzAgMjMgMTguNyA0MS43IDQxLjggNDEuNyAwIDAtMTAuMS03LTEzLjEtMjEuN2E4OSA4OSAwIDAgMS0uOC00LjVjLTIwLjMtNC4zLTI3LjktMTcuMi0yNy45LTE3LjJhNDIgNDIgMCAwIDAgMCAxLjciLz48cGF0aCBmaWxsPSIjNTMxZjdhIiBkPSJNNjQgMTAzLjJjNS45IDAgMTEuMi0uNyAxNS43LTEuOC02LTMuMi0xMi42LTcuOC0xOC41LTE0LjctMi45LTMuNC01LjctNy40LTguMS0xMi0xLjYtMy4yLTMuMS01LjMtNC4zLTguMy02LjUtMTYtNy42LTMwLjItNy42LTMwLjItNS4zIDE0LjctNS42IDI3LjEtNS42IDI3LjEuNyAzLjMgMS4zIDYuMSAyLjcgOS44IDAgMCAuMS4zLjMuOCAxLjEgMi41IDQuOCAxMC42IDEwLjQgMTguNiAxLjkgMi44IDQuMSA1LjYgNi41IDguMWE2OSA2OSAwIDAgMCAyLjYgMi43cS40IDAgLjguMSAyLjQuMiA1IC4yIi8%2BPC9zdmc%2B)](https://github.com/software-mansion/legion)
[![Legion for Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjEyLjgxIDEyLjI1IDEwMi4zOCAxMDMuNTEiPjxsaW5lYXJHcmFkaWVudCBpZD0icHl0aG9uLW9yaWdpbmFsLWEiIGdyYWRpZW50VW5pdHM9InVzZXJTcGFjZU9uVXNlIiB4MT0iNzAuMjUyIiB5MT0iMTIzNy40NzYiIHgyPSIxNzAuNjU5IiB5Mj0iMTE1MS4wODkiIGdyYWRpZW50VHJhbnNmb3JtPSJtYXRyaXgoLjU2MyAwIDAgLS41NjggLTI5LjIxNSA3MDcuODE3KSI%2BPHN0b3Agb2Zmc2V0PSIwIiBzdG9wLWNvbG9yPSIjNUE5RkQ0Ii8%2BPHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjMzA2OTk4Ii8%2BPC9saW5lYXJHcmFkaWVudD48bGluZWFyR3JhZGllbnQgaWQ9InB5dGhvbi1vcmlnaW5hbC1iIiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSIgeDE9IjIwOS40NzQiIHkxPSIxMDk4LjgxMSIgeDI9IjE3My42MiIgeTI9IjExNDkuNTM3IiBncmFkaWVudFRyYW5zZm9ybT0ibWF0cml4KC41NjMgMCAwIC0uNTY4IC0yOS4yMTUgNzA3LjgxNykiPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iI0ZGRDQzQiIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI0ZGRTg3MyIvPjwvbGluZWFyR3JhZGllbnQ%2BPHBhdGggZmlsbD0idXJsKCNweXRob24tb3JpZ2luYWwtYSkiIGQ9Ik02My40IDJjLTQuMiAwLTguMy40LTExLjggMS0xMC40IDEuOC0xMi4zIDUuNy0xMi4zIDEyLjh2OS40aDI0Ljd2My4xSDMwYy03LjIgMC0xMy41IDQuMy0xNS40IDEyLjUtMi4zIDkuNC0yLjQgMTUuMyAwIDI1LjEgMS44IDcuMyA1LjkgMTIuNSAxMy4xIDEyLjVoOC41VjY3LjJjMC04LjIgNy4xLTE1LjMgMTUuNC0xNS4zaDI0LjdjNi45IDAgMTIuMy01LjcgMTIuMy0xMi41VjE1LjhjMC02LjctNS42LTExLjctMTIuMy0xMi44LTQuMi0uNy04LjYtMS0xMi45LTF6TTUwIDkuNmMyLjUgMCA0LjYgMi4xIDQuNiA0LjcgMCAyLjYtMi4xIDQuNy00LjYgNC43LTIuNiAwLTQuNi0yLjEtNC42LTQuNyAwLTIuNiAyLjEtNC43IDQuNi00Ljd6IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDEwLjI2KSIvPjxwYXRoIGZpbGw9InVybCgjcHl0aG9uLW9yaWdpbmFsLWIpIiBkPSJNOTEuNyAyOC40djExYzAgOC41LTcuMiAxNS43LTE1LjQgMTUuN0g1MS42Yy02LjggMC0xMi4zIDUuOC0xMi4zIDEyLjV2MjMuNWMwIDYuNyA1LjggMTAuNiAxMi4zIDEyLjUgNy44IDIuMyAxNS4zIDIuNyAyNC43IDAgNi4yLTEuOCAxMi4zLTUuNCAxMi4zLTEyLjV2LTkuNEg2My45di0zLjFoMzdjNy4yIDAgOS45LTUgMTIuMy0xMi41IDIuNi03LjcgMi41LTE1LjIgMC0yNS4xLTEuOC03LjEtNS4yLTEyLjUtMTIuMy0xMi41aC05LjN6TTc3LjggODcuOWMyLjYgMCA0LjYgMi4xIDQuNiA0LjcgMCAyLjYtMi4xIDQuNy00LjYgNC43LTIuNSAwLTQuNi0yLjEtNC42LTQuNyAwLTIuNiAyLjEtNC43IDQuNi00Ljd6IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDEwLjI2KSIvPjwvc3ZnPg%3D%3D)](https://github.com/software-mansion-labs/legion-python)
[![Legion for TypeScript](https://img.shields.io/badge/TypeScript-6E7781?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjEuNSAxLjQxIDEyNSAxMjUiPjxwYXRoIGZpbGw9IiNmZmYiIGQ9Ik0yMi43IDQ3aDk5Ljd2NzMuN0gyMi43eiIvPjxwYXRoIGRhdGEtbmFtZT0ib3JpZ2luYWwiIGZpbGw9IiMzMTc4QzYiIGQ9Ik0xLjUgNjMuOXY2Mi41aDEyNXYtMTI1SDEuNXptMTAwLjctNWExNS42IDE1LjYgMCAwIDEgNy44IDQuNSAyMC42IDIwLjYgMCAwIDEgMyA0YzAgLjItNS40IDMuOC04LjcgNS44LS4xLjEtLjYtLjQtMS4xLTEuMmE3LjEgNy4xIDAgMCAwLTUuOS0zLjVjLTMuOC0uMy02LjIgMS43LTYuMiA1YTQuNiA0LjYgMCAwIDAgLjUgMi4zYy44IDEuNyAyLjQgMi44IDcuMiA0LjkgOC45IDMuOSAxMi44IDYuNCAxNS4yIDEwIDIuNyA0IDMuMiAxMC41IDEuNCAxNS4yLTIgNS4yLTYuOSA4LjctMTMuOCA5LjlhMzguMyAzOC4zIDAgMCAxLTkuNS0uMSAyMyAyMyAwIDAgMS0xMi43LTYuNmMtMS4xLTEuMy0zLjQtNC42LTMuMi00LjhhOS4zIDkuMyAwIDAgMSAxLjEtLjdMODIgMTAxbDMuNi0yLjEuOCAxLjFhMTYuOCAxNi44IDAgMCAwIDQuNyA0LjVjNCAyLjEgOS41IDEuOCAxMi4yLS42YTUuNCA1LjQgMCAwIDAgLjctNi45Yy0xLTEuNC0zLTIuNi04LjYtNS02LjUtMi44LTkuMi00LjUtMTEuOC03LjJhMTYuNSAxNi41IDAgMCAxLTMuNC02LjIgMjUgMjUgMCAwIDEtLjItOGMxLjMtNi4yIDYtMTAuNiAxMi44LTExLjlhMzEuNyAzMS43IDAgMCAxIDkuNS4zem0tMjkuMyA1LjJ2NS4xSDU2Ljd2NDYuMkg0NS4xVjY5LjNIMjguOXYtNWE0OS4yIDQ5LjIgMCAwIDEgLjEtNS4yQzI5LjEgNTkgMzkgNTkgNTEgNTloMjEuOHoiLz48L3N2Zz4%3D)](https://github.com/software-mansion-labs/legion-typescript)

[![CI](https://github.com/software-mansion-labs/legion-python/actions/workflows/ci.yml/badge.svg)](https://github.com/software-mansion-labs/legion-python/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/swmansion-legion.svg)](https://pypi.org/project/swmansion-legion/)
[![Python](https://img.shields.io/pypi/pyversions/swmansion-legion.svg)](https://pypi.org/project/swmansion-legion/)
[![License](https://img.shields.io/pypi/l/swmansion-legion.svg)](https://github.com/software-mansion-labs/legion-python/blob/main/LICENSE)

Legion is a Python runtime for AI agents that live inside your application and get things done by writing code.

You give an agent some of your classes as tools. When it gets a task, the agent reads the tools' source, writes a Python script, runs it in a sandbox, looks at the result and keeps going until the task is done. One step can loop and branch over your data instead of making an LLM round trip per tool call. [Anthropic on why code execution beats tool calling](https://www.anthropic.com/engineering/code-execution-with-mcp).

You can run an agent two ways:

- **In your app.** Your code hands the agent a task, and Legion calls the LLM, runs the code it writes and gives you the answer.
- **Over MCP.** Claude Code, Cursor or another MCP client connects to your app. Its model writes the code and Legion runs it in the agent's sandbox, so your app needs no API key.

Both share your tools, the sandbox, persistence and rate limits.

Legion isn't a coding agent - it won't edit your codebase. Use Claude Code or Codex for that.

Not on Python? There's also the original [Legion for Elixir](https://github.com/software-mansion/legion) and [Legion for TypeScript](https://github.com/software-mansion-labs/legion-typescript).

## Installation

```sh
uv add "swmansion-legion[openai]"  # or: pip install "swmansion-legion[openai]"
export OPENAI_API_KEY=...          # the default model is openai:gpt-5.6-luna
```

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
# uv add "swmansion-legion[mcp]" uvicorn
from legion.mcp import MCPServer

server = MCPServer(SupportAgent, name="my_app", version="1.0.0")
app = server.streamable_http_app()  # an ASGI app
```

Run `uvicorn my_app:app` and add `http://localhost:8000/mcp` to your client as an HTTP server. Its model gets two tools: `help` to read your tools' source, and `repl` to run Python in the agent's sandbox.

Before you expose it, add authorization. Until then, tools see no user and anyone who reaches the endpoint can run code in your sandbox. Pass `token_verifier` and `auth` to `streamable_http_app`, and a `session` function to `MCPServer`; [`legion.mcp`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/mcp.py) shows how.

## Features

- **Tools.** Any subclass of `Tool` is a tool. The agent reads its source and docstrings, so there's no schema to keep in sync. Every public method is callable and its result can reach the LLM, so keep each tool a small facade that returns plain data.
- **Sandbox.** Agents write Python that runs in [Monty](https://github.com/pydantic/monty), an interpreter built for model-written code. Each evaluation runs in its own worker process, with limits on time, memory and tool calls. Your tools are the only way out. It runs a subset of Python, without class inheritance, generators or third-party packages, and the agent is told so. See [`legion.sandbox`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/sandbox.py).
- **Authorization.** Tools read the current user from [`legion.vault`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/vault.py) and authorize each call themselves, as a request handler would. Generated code can't read or change the vault, so it can't act as someone else or get at credentials kept there. It still picks the arguments, so check them: `track(order_id)` above passes the user along so `orders.tracking` can refuse someone else's order.
- **Long-lived agents.** `legion.start` starts an agent that keeps its conversation across calls to `agent.call`. Agents are asyncio tasks that handle one request at a time.
- **Sub-agents.** With `AgentTool`, an agent's code hands subtasks to other agents, one at a time or in parallel. To split the work in your own code rather than leave it to the LLM, `legion.parallel` runs several agents at once and `legion.pipeline` feeds each agent's answer to the next.
- **Persistence.** Conversations can be saved in Postgres, and `legion.resume` brings an agent back after a crash or deploy. A running agent lives in one process's memory, so send every request for one `agent_id` to the same process: `uvicorn --workers N` and gunicorn don't route by id, and two processes serving one id can lose each other's turns. See [`legion.store`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/store.py) and [`legion.postgres`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/postgres.py).
- **Rate limiting.** Each user, IP or tenant gets caps on agents, tokens and code evaluations per time window, and on concurrent turns. A turn is checked before it runs, so a denied one never reaches the LLM. See [`legion.rate_limiter`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/rate_limiter.py).
- **Guards.** An `eval_guard` vets generated code before it runs, and `LLMGuard` builds one from a policy in plain language. See [`legion.guard`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/guard.py).
- **Observability.** Legion emits [telemetry events](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/telemetry.py) for every turn, model request and evaluation, and ships a default logger: `legion.telemetry.attach_default_logger()`.

## Configuration

Set defaults for all agents with `legion.configure`, override them per agent in `config`, or per call as keyword arguments to `start` and `execute`:

```python
legion.configure(model="openai:gpt-5.6-luna", max_iterations=10)


class QuickAgent(Agent):
    "Answers in a few steps."

    config = {"max_iterations": 5, "sandbox_timeout": 10}


await legion.execute(QuickAgent, "What is 6 * 7?", max_retries=1)
```

`model` is a `provider:model` string. `openai` and `ollama` are built in, and [`legion.llm`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/llm/__init__.py) shows how to register any OpenAI-compatible server or a provider of your own. See [`legion.Config`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/config.py) for the other options, and [`legion.Agent`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/agent.py) for what an agent class can define, like `system_prompt` and `output_schema` (structured output).

Generated code makes at most 1,000 tool calls per evaluation; `sandbox_max_tool_calls` changes that. The process runs at most one evaluation per CPU at once, and one authenticated MCP caller at most half of them. Both caps belong to the whole process, so they're set with `legion.configure`, not per agent:

```python
legion.configure(max_concurrent_evaluations=16, max_evaluations_per_principal=4)
```

See [`legion.evaluation_slots`](https://github.com/software-mansion-labs/legion-python/blob/main/src/legion/evaluation_slots.py).

## Development

```sh
uv sync --all-extras
uv run pytest              # offline; the Postgres tests need one on localhost and skip without it
uv run ruff check && uv run pyright
LEGION_LIVE_TESTS=1 uv run pytest -m live   # calls a real model, needs OPENAI_API_KEY
```

## Authors

Legion for Python is created by Software Mansion.

Since 2012 [Software Mansion](https://swmansion.com/?utm_source=git&utm_medium=readme&utm_campaign=legion-python) is a software agency with experience in building web and mobile apps as well as complex multimedia solutions. We are Core React Native Contributors, Elixir ecosystem experts, and live streaming and broadcasting technologies specialists. We can help you build your next dream product - [Hire us](https://swmansion.com/contact/projects).

Copyright 2026, [Software Mansion](https://swmansion.com/?utm_source=git&utm_medium=readme&utm_campaign=legion-python)

## License

MIT License - see [LICENSE](https://github.com/software-mansion-labs/legion-python/blob/main/LICENSE) for details.
