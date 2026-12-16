from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from ..tool import Tool

Handler = Callable[[str, Mapping[str, Any]], str | Awaitable[str]]


class HumanTool(Tool):
    """Asks a human a question in the middle of a run.

    Give it the function that reaches your human and returns their answer:

        async def ask_in_chat(question: str, context: dict) -> str:
            return await chat.prompt(context["agent_id"], question)

        class IntakeAgent(Agent):
            "Collects what is needed to open a ticket."

            tools = [HumanTool(handler=ask_in_chat, timeout=300)]

    `handler` may be a plain function, which then runs in a worker thread.
    `context` carries the asking agent's `agent_id`. `timeout` is how many
    seconds to wait for the answer; without one the wait is unbounded.

    `ask` waits inside the code evaluation, so the agent's `sandbox_timeout`
    (60 seconds by default) still applies and stops the evaluation whatever
    this timeout says. Raise it, or set it to `None`, for agents that wait on
    humans. The evaluation keeps its slot while it waits (see
    `legion.evaluation_slots`).

    Left out when the agent is served over MCP, where an outside caller
    would write what your human reads as the agent's question.
    """

    mcp = False

    def __init__(self, handler: Handler | None = None, timeout: float | None = None) -> None:
        self._handler = handler
        self._timeout = timeout

    def description(self) -> str:
        return _DESCRIPTION

    async def ask(self, question: str) -> str:
        """Asks a human a question, waits for them to respond and returns their answer."""
        from .. import evaluation
        from ..agent import current_agent

        if not isinstance(question, str):
            raise TypeError("HumanTool.ask takes the question as a string")
        if evaluation.scope().action == "eval_and_complete":
            raise RuntimeError(
                "HumanTool.ask must run under eval_and_continue: with eval_and_complete the "
                "turn ends when this code returns and the human's answer is discarded. "
                "Re-run this code with action eval_and_continue, then act on the answer."
            )
        if self._handler is None:
            raise ValueError("HumanTool requires a handler: HumanTool(handler=ask_a_human)")

        agent = current_agent()
        context = {"agent_id": agent.agent_id if agent else None}
        try:
            async with asyncio.timeout(self._timeout):
                if inspect.iscoroutinefunction(self._handler):
                    return await self._handler(question, context)
                answer = await asyncio.to_thread(self._handler, question, context)
                return await answer if inspect.isawaitable(answer) else answer
        except TimeoutError:
            raise TimeoutError(
                f"HumanTool: timed out waiting for human response after {self._timeout:g}s"
            ) from None


_DESCRIPTION = """\
HumanTool - asks a human a question mid-execution.

    answer = await HumanTool.ask("What format do you prefer?")

Waits until they respond and returns their answer as a string.

Only works under `eval_and_continue` - the answer comes back to you as the
result of the execution so you can act on it. Under `eval_and_complete` the
turn would end the moment your code returns and the answer would be
discarded, so `ask` raises there.
"""
