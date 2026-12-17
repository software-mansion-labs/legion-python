# Changelog

## v0.1.0 - 2026-12-17

The first release of Legion for Python, a port of [Legion for Elixir](https://github.com/software-mansion/legion). An agent answers by writing Python that calls your tools. That code runs in [Monty](https://github.com/pydantic/monty), an interpreter built for code written by models, in its own worker process, so a script that loops or crashes can't take your app down. Needs Python 3.11 or later.

- **Tools are plain classes** - subclass `legion.Tool`, add it to a `legion.Agent`'s `tools`, and the model reads its source and docstrings; no schema to keep in sync
  - Tools read the current user from `legion.vault`, which generated code can't reach
- **Agents** - `legion.execute` runs one task, `legion.start` keeps a conversation going, and `legion.parallel` and `legion.pipeline` combine runs
  - `output_schema` makes an agent answer in the shape of your JSON Schema, and messages can carry images (`legion.Image`)
  - `AgentTool` hands work to sub-agents, 10 at once per agent by default (`max_sub_agents`), and `HumanTool` asks a person
  - `Agent.cancel` stops an agent at once and closes its turn for good. The conversation keeps the finished steps and tells the model the request was dropped
- **Sandbox** - generated code has no files, network or environment variables and runs under time and memory limits; your tools are its only way out
  - At most 1,000 tool calls per evaluation (`sandbox_max_tool_calls`), 32 `async` ones at once
  - By default a process runs one evaluation per CPU at once, and one MCP caller with a verified token at most half of them; change both with `legion.configure(max_concurrent_evaluations=..., max_evaluations_per_principal=...)`
- **MCP server** - `legion.mcp.MCPServer` serves an agent to Claude Code, Cursor and other MCP hosts as `repl` and `help` tools, over stdio or Streamable HTTP
  - By default each session's agent keeps its last 40 messages and 1 MB of variables, and at most 100 sessions are open at once over HTTP
  - Bearer tokens through a `token_verifier`, and a `session` function that picks each caller's agent, vault and rate limits
  - Over HTTP, a browser request from an origin that isn't local or listed in `allowed_origins` gets a 403
  - `AgentTool` and `HumanTool` are left out, since the caller writes the code
  - Needs the `mcp` extra
- **Persistence** - conversations live in memory or in Postgres (`legion.postgres.PostgresStore`, `postgres` extra), and `legion.resume` brings one back after a restart
  - `legion.recover_interrupted` finishes the turns a crash cut short: from their last step when the store has `persistence_frequency="step"`, otherwise from the user's message. Its `start_options` gives each recovered turn its vault
  - A running agent lives in one process, so send all requests for one agent id to the same process
  - With `PostgresStore`, a turn that would overlap one in another process fails with `ClaimedElsewhere`, and recovery skips turns a live process is running. Every process of a rolling deploy can recover on boot, and on a timer for turns cut short later
- **Rate limits** - caps per user, IP or tenant on agents, running agents, tokens and evaluations
  - `InMemoryRateLimiter` counts in one process, and `legion.postgres.PostgresRateLimiter` across all of them, except running agents, which it caps per process
- **Eval guard** - an `eval_guard` vets code before it runs, and `legion.guard.LLMGuard` builds one from a policy in plain language
- **Models** - `openai` and `ollama` built in, on the OpenAI SDK (`openai` extra); add any other with `legion.llm.register`
- **Telemetry** - events for every turn, model request and evaluation, and a default logger (`legion.telemetry.attach_default_logger`)
