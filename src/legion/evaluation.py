"""Evaluates a piece of generated code on behalf of an agent.

The single path through which any driver - the executor's loop, an MCP
`repl` call, `Agent.eval` - runs code in an agent's sandbox. It composes
what the agent's config asks for: the eval guard's review, the evaluation
itself on one of the process's evaluation slots and under the configured
limits, and the size check of the variables the code leaves behind.
"""

from __future__ import annotations

import contextvars
import pprint
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import _codec, evaluation_slots, guard, telemetry
from .errors import EvalError
from .messages import truncate
from .sandbox import Evaluation, Limits, SandboxError
from .tool import Tool

if TYPE_CHECKING:
    from .agent import Agent


@dataclass(frozen=True)
class Scope:
    """What the code being evaluated runs as: its tools and the action that ran it."""

    tools: tuple[Tool, ...]
    action: str


_scope: contextvars.ContextVar[Scope | None] = contextvars.ContextVar(
    "legion_evaluation", default=None
)


def scope() -> Scope:
    """The evaluation the calling tool method is part of."""
    current = _scope.get()
    if current is None:
        raise RuntimeError("no evaluation is running in this context")
    return current


def tools_of(agent: Agent, excluded: Sequence[Tool] = ()) -> tuple[Tool, ...]:
    """The tools an agent's code may call: the listed ones not excluded, and `Help`."""
    from .tools.help import HELP

    listed = [tool for tool in agent.resolved_tools if tool not in excluded]
    return (*listed, HELP)


async def run(
    agent: Agent,
    code: str,
    bindings: Any,
    *,
    action: str,
    excluded: Sequence[Tool] = (),
    claim: evaluation_slots.Claim | None = None,
) -> Evaluation:
    """Evaluates `code` for `agent` over `bindings`, on a slot taken as `claim` says.

    Raises `EvalError` when the guard refuses the code, no evaluation slot
    frees up in time, the evaluation fails, or the variables it leaves behind
    would exceed `max_bindings_bytes`; the bindings given stand in that case,
    as after any error, and the sub-agents the code started are stopped,
    since their ids went with its variables.
    """
    tools = tools_of(agent, excluded)
    references = [reference for tool in tools for reference in tool.references()]
    sub_agents_before = set(agent.sub_agents)
    token = _scope.set(Scope(tools, action))

    outcome: Evaluation | EvalError
    try:
        with telemetry.span("legion.sandbox.eval", {"agent": type(agent), "code": code}) as stop:
            try:
                outcome = await _guarded(agent, code, bindings, tools, references, claim)
            except EvalError as error:
                # Reported as a finished span: failing code is an outcome, not a fault.
                outcome = error
                stop.update(success=False, error=str(error))
            else:
                stop.update(success=True, result=outcome.value)
    finally:
        _scope.reset(token)

    if isinstance(outcome, EvalError):
        agent._stop_sub_agents_since(sub_agents_before)
        raise outcome
    return outcome


async def _guarded(
    agent: Agent,
    code: str,
    bindings: Any,
    tools: Sequence[Tool],
    references: Sequence[type],
    claim: evaluation_slots.Claim | None,
) -> Evaluation:
    config = agent.effective_config
    context = guard.GuardContext(type(agent), agent.agent_id, tools)
    verdict = await guard.review(config.eval_guard, code, context, timeout=config.llm_timeout)
    if isinstance(verdict, guard.Deny):
        raise EvalError(f"refused by {type(config.eval_guard).__name__}: {verdict.reason}")

    async with evaluation_slots.slot_for(agent, config.sandbox_timeout, claim) as timeout:
        limits = Limits(
            timeout=timeout,
            max_memory=config.sandbox_max_memory,
            max_tool_calls=config.sandbox_max_tool_calls,
        )
        try:
            evaluation = await config.sandbox.execute(code, [*tools, *references], bindings, limits)
        except SandboxError as error:
            raise EvalError(str(error)) from None

    _check_bindings_size(evaluation.bindings, config)
    return evaluation


def format_result(evaluation: Evaluation, bindings: Any, agent: Agent) -> str:
    """A successful evaluation as the text the model reads back: the value, what
    the code printed, and the variables now in scope, each cut to `max_message_length`."""
    config = agent.effective_config
    max_length = config.max_message_length
    value = _show(evaluation.value, max_length)
    text = f"Code executed successfully. Result:\n```\n{value}\n```\n"

    if evaluation.output:
        text += f"\nOutput:\n```\n{truncate(evaluation.output.rstrip(), max_length)}\n```\n"

    names = [f"`{name}`" for name in config.sandbox.binding_names(bindings)]
    if names:
        text += f"\nAvailable variables: {truncate(', '.join(names), max_length)}"
    return text


def _show(value: Any, max_length: int | None) -> str:
    """The value as Python writes it, laid out over lines when long, and cut to
    `max_length` bytes. A value too long to show is cut as it is written, so a
    huge one costs no more than the text shown of it; how much of it is left
    out is then not known, and the notice says only where it was cut."""
    if max_length is None:
        shown = repr(value)
    else:
        shown = ""
        for piece in _pieces(value, max_length):
            shown += piece
            if len(shown) > max_length:
                kept = shown.encode("utf-8", "replace")[:max_length].decode("utf-8", "ignore")
                return f"{kept}\n\n[... cut at {max_length} bytes; the value is larger ...]"
    if len(shown) > 100 and not isinstance(value, (str, bytes, int, float)):
        shown = pprint.pformat(value, width=100)
    return truncate(shown, max_length)


def _pieces(value: Any, limit: int) -> Iterator[str]:
    """`repr(value)` in pieces, for the containers code returns."""
    if isinstance(value, (str, bytes)):
        yield repr(value[: limit + 1])
    elif type(value) in _BRACKETS:
        opening, closing = _BRACKETS[type(value)]
        if isinstance(value, (set, frozenset)) and not value:
            yield f"{type(value).__name__}()"
            return
        yield opening
        for index, item in enumerate(value):
            if index:
                yield ", "
            yield from _pieces(item, limit)
        yield "," + closing if isinstance(value, tuple) and len(value) == 1 else closing
    elif type(value) is dict:
        yield "{"
        for index, (key, item) in enumerate(value.items()):
            if index:
                yield ", "
            yield from _pieces(key, limit)
            yield ": "
            yield from _pieces(item, limit)
        yield "}"
    else:
        yield repr(value)


_BRACKETS = {
    list: ("[", "]"),
    tuple: ("(", ")"),
    set: ("{", "}"),
    frozenset: ("frozenset({", "})"),
}


def format_error(error: Any) -> str:
    """Any failure as text that is safe to send to a model or an MCP host."""
    text = error if isinstance(error, str) else str(error) or type(error).__name__
    return text.encode("utf-8", "replace").decode("utf-8")


def _check_bindings_size(bindings: Any, config: Any) -> None:
    # "iteration" drops the variables after every execution, so their size never matters.
    if config.binding_scope == "iteration" or config.max_bindings_bytes is None:
        return
    size = len(_codec.dumps(bindings))
    if size > config.max_bindings_bytes:
        raise EvalError(
            f"variables would take {size} bytes, over the {config.max_bindings_bytes} byte "
            "limit; the result was discarded, keep less in variables"
        )
