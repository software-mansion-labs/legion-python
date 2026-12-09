# Changelog

## v0.1.0 - Unreleased

The first release: [Legion](https://github.com/software-mansion/legion)'s agents for Python applications. An agent answers by writing Python that calls your tools, and the code runs in [Monty](https://github.com/pydantic/monty), one worker process per evaluation.

- **Agents** - `evoca.start` and `evoca.execute`, composed with `parallel` and `pipeline`; sub-agents through `AgentTool`, and a person in the loop through `HumanTool`. The sub-agents code starts stop when the code fails, since their ids went with its variables
- **Cancellation** - `Agent.cancel`, and any cancellation of an agent `execute` or `async with` owns, ends its turn for good: the conversation keeps the steps it finished and a note telling the model the request was dropped, so neither `resume`, recovery nor the next turn takes it up again. A turn a crash left behind is closed the same way by the next start of its id
- **MCP server** - `evoca.mcp.MCPServer` serves an agent to MCP hosts as `repl` and `help` tools, over stdio or Streamable HTTP; needs the `mcp` extra. A session's agent keeps the last 40 messages and 1 MB of variables unless its settings say otherwise, and at most 100 sessions are open at once over HTTP, so memory stays bounded. A call takes one of the `max_concurrent_evaluations` slots only while its code runs, and one principal holds at most half of them (`max_evaluations_per_principal`)
- **Persistence** - `InMemoryStore`, and `evoca.postgres.PostgresStore`, whose step checkpoints let `evoca.recover_interrupted` finish turns a crash cut short, each with the vault and rate limit its `start_options` function gives it; needs the `postgres` extra. A conversation's size is not capped, as the store is trusted: one with many photos keeps working, up to Postgres's 1 GB a row
- **Several processes** - with `PostgresStore`, every turn claims its conversation for its process with an advisory lock, so a turn that would overlap one in another process fails with `ClaimedElsewhere` instead of running twice, and `recover_interrupted` skips the turns live processes are running, so every process of a rolling deploy can run it on boot
- **Rate limits** - started agents, running agents, tokens and evaluations per identity, in memory or in Postgres, which counts every limit across processes except running agents, capped per process
- **Guards and structured output** - an `eval_guard` vets code before it runs, `LLMGuard` writes one from a policy in plain language, and `output_schema` holds an agent's answer to a JSON Schema
- **Models** - `openai` and `ollama` built in on the OpenAI SDK, with the `openai` extra; any other through `evoca.llm.register`
- **Telemetry** - events for every turn, model request and evaluation, and a default logger
