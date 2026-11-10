from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

from ..tool import Tool


class AgentTool(Tool):
    """Delegates tasks to sub-agents.

    List the agents the calling agent may use; any other is refused:

        class LeadAgent(Agent):
            "Plans the work and hands it out."

            tools = [AgentTool(agents=[WorkerAgent, ResearchAgent])]

    Generated code names a sub-agent by its class name. `call` with a class
    runs one task, `start` returns an id that `call` and `cast` take to hold a
    conversation and `stop` ends, and `parallel` runs several tasks at once.

    A sub-agent inherits the calling agent's store, rate limit, vault and
    context variables. Two settings of the calling agent's config bound its
    sub-agents: `max_sub_agents`, how many long-lived ones may run at once
    and how many tasks one `parallel` takes, and `sub_agent_idle_timeout`,
    how long a long-lived one may go without a message before it stops.

    Blocking calls run inside the calling agent's evaluation, so the whole
    sub-agent run counts against its `sandbox_timeout` (60 seconds by
    default) and is stopped with it. Raise it for agents that delegate.

    Left out when the agent is served over MCP, where sub-agents would run
    tasks an outside caller writes, on the application's model.
    """

    mcp = False

    def __init__(self, agents: Sequence[type] = ()) -> None:
        self._agents = tuple(agents)

    def references(self) -> Sequence[type]:
        return self._agents

    def description(self) -> str:
        if self._agents:
            listed = "\n".join(
                f"  - `{agent.__name__}` - {_summary(agent)}" for agent in self._agents
            )
        else:
            listed = "  (none configured - this tool will raise on any call)"
        return _DESCRIPTION.format(agents=listed)

    async def call(self, agent: Any, task: Any) -> Any:
        """Runs `task` on an agent class, or sends it as a message to a sub-agent id
        from `start`, and returns the answer.

        With a class, the sub-agent runs to completion and is discarded. With
        an id, the sub-agent continues its conversation. Raises when the
        sub-agent could not finish, when the class is not in the allowed
        list, or when this agent has no running sub-agent with that id.
        """
        from .. import runs

        if isinstance(agent, type):
            return await runs.execute(self._allowed(agent), task)
        return await self._owned(agent).call(task)

    async def start(self, agent: Any, task: Any = None) -> str:
        """Starts a sub-agent that keeps its conversation across messages and returns its id.

        Pass the id to `call`, `cast` and `stop`. With a `task`, it is sent to
        the sub-agent without waiting for the answer.

        Only the agent that started the sub-agent reaches it by its id. The
        sub-agent stops when that agent stops, when `stop` stops it, or after
        the starting agent's `sub_agent_idle_timeout` without a message, so
        one whose id was lost does not run on. Unless the starting agent's
        `binding_scope` is `"conversation"`, it also stops when the turn that
        started it ends, with the variables that could hold its id.

        Raises when the class is not in the allowed list, when the starting
        agent already runs its `max_sub_agents`, or when a rate limit denies
        the start.
        """
        from .. import agent as agents

        agent_class = self._allowed(agent)
        owner = _owner()
        limit = owner.effective_config.max_sub_agents
        running = sum(1 for sub_agent in owner.sub_agents.values() if sub_agent.running)
        if running >= limit:
            raise ValueError(
                f"this agent already runs {running} sub-agents, as many as it may "
                "(max_sub_agents); stop one with stop() first"
            )

        sub_agent = await agents.start(
            agent_class,
            idle_timeout=owner.effective_config.sub_agent_idle_timeout,
            _owner=owner,
        )
        if task is not None:
            sub_agent.cast(task)
        return sub_agent.agent_id

    async def stop(self, agent_id: str) -> None:
        """Stops a sub-agent from `start`, after the turn it is running, if any."""
        await self._owned(agent_id).stop()

    async def cast(self, agent_id: str, message: Any) -> None:
        """Sends `message` to a sub-agent from `start` without waiting for the answer."""
        self._owned(agent_id).cast(message)

    async def parallel(self, tasks: Sequence[Any], timeout: float | None = None) -> list[Any]:
        """Runs several one-off sub-agent tasks at once and returns their answers in task order.

        `tasks` is a list of `(agent_class, task)` pairs. Raises when any of
        them could not finish, when a class is not in the allowed list, or
        when there are more tasks than the agent's `max_sub_agents`.
        """
        from .. import runs

        pairs = []
        for pair in tasks:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"expected (agent, task) pairs, got: {pair!r}")
            pairs.append((self._allowed(pair[0]), pair[1]))

        limit = _owner().effective_config.max_sub_agents
        if len(pairs) > limit:
            raise ValueError(
                f"parallel() got {len(pairs)} tasks, more than this agent may run at once "
                f"(max_sub_agents is {limit}); split them across calls"
            )
        return await runs.parallel(pairs, timeout=timeout)

    def _allowed(self, agent_class: Any) -> type:
        if agent_class not in self._agents:
            allowed = ", ".join(agent.__name__ for agent in self._agents) or "none"
            name = getattr(agent_class, "__name__", repr(agent_class))
            raise ValueError(f"agent {name} is not allowed; allowed agents: {allowed}")
        return agent_class

    def _owned(self, agent_id: Any) -> Any:
        sub_agent = _owner().sub_agents.get(agent_id) if isinstance(agent_id, str) else None
        if sub_agent is None or not sub_agent.running:
            raise ValueError(
                f"{agent_id!r} is not a running sub-agent of this agent - it stopped, was idle "
                "too long, or another agent started it. Start one with start(), or run a "
                "one-off task by calling an agent class"
            )
        return sub_agent


def _owner() -> Any:
    from ..agent import current_agent

    owner = current_agent()
    if owner is None:
        raise RuntimeError("AgentTool runs inside an agent's evaluation")
    return owner


def _summary(agent_class: type) -> str:
    return " ".join(inspect.cleandoc(agent_class.__doc__ or "").split("\n\n", 1)[0].split())


_DESCRIPTION = """\
Delegate work to sub-agents. A sub-agent sees only the task you pass it,
so make the task self-contained.

## Your sub-agents

{agents}

## One-shot

`task` is a string, or any plain data:

    answer = await AgentTool.call(SomeAgent, "Summarize the Python 3.14 changelog")
    answer

Returns the sub-agent's answer. Raises `RuntimeError` when the sub-agent
could not finish; catch it to carry on without that answer.

## Parallel

Each task is a full sub-agent run: N calls in sequence take N runs,
`parallel` takes about one. Save the results in one execution and shape
them in the next - an error discards the whole execution, sub-agent work
included.

    results = await AgentTool.parallel([
        (SomeAgent, first_input),
        (SomeAgent, second_input),
    ])
    results

Returns the answers as a list in task order. Next execution:

    [result["title"] for result in results]

## Long-lived sub-agent

`call` with an agent and `parallel` discard the sub-agent when it
finishes. `start` keeps it running, so later messages continue its
conversation - use it only when they depend on earlier ones. It returns an
id: keep it in a variable and pass it to `call(id, message)`, which waits
for the answer, or `cast(id, message)`, which does not.

    writer = await AgentTool.start(WriterAgent)
    await AgentTool.call(writer, "Draft a release note for v2.")

A later execution continues the same conversation:

    await AgentTool.cast(writer, "Also drop the marketing line.")
    await AgentTool.call(writer, "Tighten the second paragraph.")

Only a few run at once: `await AgentTool.stop(writer)` one you are done
with. One left without messages for a while stops on its own.
"""
