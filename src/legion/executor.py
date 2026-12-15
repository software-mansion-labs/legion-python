"""Drives the model's loop for one turn of an agent.

Given the conversation so far, asks the model for its next action, runs the
code it wrote, feeds the result back, and repeats until the model finishes
or a limit cancels the turn.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import _schema, evaluation, llm, prompt, telemetry
from .errors import Cancelled, EvalError, MaxIterationsReached, MaxRetriesReached
from .messages import Message, now, truncate
from .store import ExecutorState

if TYPE_CHECKING:
    from .agent import Agent

ACTIONS = ("eval_and_continue", "eval_and_complete", "return", "done")

Checkpoint = Callable[
    [Sequence[Message], Any, ExecutorState, Sequence[dict[str, Any]]], Awaitable[None]
]

_RETURN_PLAIN_TEXT = (
    "Finish the turn with your final answer and no code execution. The result is plain text "
    "shown to the user - never wrap it in JSON. Only use when the task is fully done - not to "
    "report in-progress work, ask the user something, or bail out of execution errors (fix "
    "the code and re-run instead). The result is a final answer, not a chat message: never "
    'return a status like "starting" or "working on it" - do the work first.'
)

_DESCRIPTIONS = {
    "eval_and_continue": (
        "Execute code and continue the turn. Use when you need the result before deciding "
        "the next step."
    ),
    "eval_and_complete": (
        "Finish the turn with the code's result. Use when the final answer comes from "
        "executing code."
    ),
    "return": (
        "Finish the turn with a result and no code execution. Only use when the task is fully "
        "done - not to report in-progress work, ask the user something, or bail out of "
        "execution errors (fix the code and re-run instead). The result is a final answer, "
        'not a chat message: never return a status like "starting" or "working on it" - do '
        "the work first."
    ),
    "done": (
        "Finish the turn with no result to return. This ends your run - nothing executes "
        "after it, so only use it when everything you were asked to do is fully done. Never "
        "announce upcoming work and then pick this action; do the work first "
        "(eval_and_continue)."
    ),
}


@dataclass
class Turn:
    """How a turn ended: with `value`, or cancelled.

    `messages` is the whole conversation after the turn and `bindings` the
    variables it left. `usage` has one dict per model request, in order: what
    the provider reported, `"at"`, `"message_index"` (the position in
    `messages` of the assistant message the request produced, or `None`) and
    `"evals": 1` when the request's action ran code.
    """

    value: Any = None
    cancelled: Cancelled | None = None
    messages: list[Message] = field(default_factory=list)
    bindings: Any = None
    usage: list[dict[str, Any]] = field(default_factory=list)


def action_schema(agent: Agent) -> dict[str, Any]:
    """The JSON schema of the object the model answers each step with."""
    agent_class = type(agent)
    actions = list(agent_class.action_types)
    plain_text = prompt.plain_text_output(agent_class)
    described = "\n".join(
        f'- "{action}": '
        + (_RETURN_PLAIN_TEXT if action == "return" and plain_text else _DESCRIPTIONS[action])
        for action in actions
    )
    language = agent.effective_config.sandbox.language
    return {
        "type": "object",
        "required": ["action", "code", "result"],
        "additionalProperties": False,
        "properties": {
            "action": {
                "type": "string",
                "enum": actions,
                "description": "The action to take:\n" + described,
            },
            "code": {
                "type": "string",
                "description": (
                    f"{language} code to execute. Required for eval_* actions. "
                    "Empty string otherwise."
                ),
            },
            "result": _closed(agent_class.output_schema),
        },
    }


async def run(
    agent: Agent,
    messages: Sequence[Message],
    bindings: Any,
    executor_state: ExecutorState | None = None,
    checkpoint: Checkpoint | None = None,
    *,
    progress: Turn | None = None,
) -> Turn:
    """Runs the loop over `messages`, which end with what the model must answer.

    `executor_state` continues a turn from a step checkpoint: `"awaiting_llm"`
    under its saved counters, `"completing"` without another model request.
    `checkpoint`, when given, is awaited after every eval result and
    recoverable error with the state to continue from; if it raises, the turn
    stops there, before the next model request. `progress`, when given, is
    the `Turn` the loop keeps up to date as it goes and returns, so a caller
    whose turn is cut short still has what it did: the messages so far, the
    variables of the last step that finished, and the usage of the requests
    that answered. Its last message is the assistant's while that message's
    code runs.
    """
    config = agent.effective_config
    turn = Turn() if progress is None else progress
    turn.messages[:] = messages
    turn.bindings = bindings
    conversation, usage = turn.messages, turn.usage
    iteration = retries = 0

    if executor_state is not None:
        if executor_state.phase == "completing":
            return turn
        iteration, retries = executor_state.iteration, executor_state.retries
    llm.resolve(config.model)

    def finished(value: Any = None, cancelled: Cancelled | None = None) -> Turn:
        turn.value, turn.cancelled = value, cancelled
        return turn

    while True:
        if iteration >= config.max_iterations:
            return finished(cancelled=MaxIterationsReached())

        metadata = {"agent": type(agent), "iteration": iteration}
        with telemetry.span("legion.iteration", metadata) as stop:
            action, failure = await _next_action(agent, conversation, usage, iteration)
            stop["action"] = action.get("action") if action else None

            if action is not None:
                kind = action["action"]
                code = action.get("code")
                if kind == "return":
                    failure = _unmatched(agent, action.get("result"))
                    if failure is None:
                        return finished(action.get("result"))
                elif kind == "done":
                    return finished()
                elif isinstance(code, str) and code:
                    # Set before the run so a failed evaluation counts too: this is
                    # what a `max_evals` rate limit counts.
                    usage[-1]["evals"] = 1
                    try:
                        result = await evaluation.run(agent, code, bindings, action=kind)
                    except EvalError as error:
                        failure = str(error)
                    else:
                        bindings = None if config.binding_scope == "iteration" else result.bindings
                        turn.bindings = bindings
                        text = evaluation.format_result(result, bindings, agent)
                        conversation.append(Message("eval_result", text))
                        if kind == "eval_and_complete":
                            failure = _unmatched(agent, result.value)
                        if failure is None:
                            if kind == "eval_and_complete":
                                state = ExecutorState("completing", iteration, 0)
                            else:
                                iteration, retries = iteration + 1, 0
                                state = ExecutorState("awaiting_llm", iteration, 0)
                            if checkpoint is not None:
                                await checkpoint(conversation, bindings, state, usage)
                            if kind == "eval_and_complete":
                                return finished(result.value)
                            continue
                else:
                    failure = f"Unexpected action: {action!r}"

        if isinstance(failure, Exception):
            request_error, failure = failure, f"LLM request failed: {failure!r}"
        else:
            request_error = None
        if retries >= config.max_retries:
            cancelled = MaxRetriesReached()
            cancelled.__cause__ = request_error
            return finished(cancelled=cancelled)
        text = truncate(evaluation.format_error(failure), config.max_message_length)
        if not isinstance(failure, _Unmatched):
            text = f"Code execution failed:\n\n{text}\n\nPlease fix the error and try again."
        conversation.append(Message("error", text))
        retries += 1
        if checkpoint is not None:
            state = ExecutorState("awaiting_llm", iteration, retries)
            await checkpoint(conversation, bindings, state, usage)


async def _next_action(
    agent: Agent, conversation: list[Message], usage: list[dict[str, Any]], iteration: int
) -> tuple[dict[str, Any] | None, str | Exception | None]:
    """Asks the model for its next action: the action, or why there is none,
    which is the exception when the request itself failed.

    A usable response is appended to `conversation` as the assistant's
    message; every response that arrived adds its usage to `usage`.
    """
    config = agent.effective_config
    agent_class = type(agent)
    message_count = len(conversation)
    metadata = {
        "agent": agent_class,
        "model": config.model,
        "message_count": message_count,
        "iteration": iteration,
    }

    with telemetry.span("legion.llm.request", metadata) as stop:
        try:
            async with asyncio.timeout(config.llm_timeout):
                completion = await llm.generate_object(
                    config.model, conversation, action_schema(agent)
                )
        except Exception as error:
            stop["error"] = error
            return None, error

        entry = {**_text_keys(completion.usage), "at": now()}
        usage.append(entry)
        stop["usage"] = entry

        action = completion.object
        if not isinstance(action, Mapping):
            entry["message_index"] = None
            failure = "LLM response contained no structured object"
            stop["error"] = failure
            return None, f"LLM response object invalid: {failure!r}"

        action = dict(action)
        entry["message_index"] = message_count
        conversation.append(Message("assistant", json.dumps(action)))
        stop["object"] = action

    allowed = list(agent_class.action_types)
    if "action" not in action:
        return None, f"Response missing required 'action' field, got: {action!r}"
    if action["action"] not in allowed:
        return None, (
            f"Action {action['action']!r} is not allowed for {agent_class.__name__}. "
            f"Allowed: {allowed!r}"
        )
    return action, None


def _unmatched(agent: Agent, result: Any) -> str | None:
    """Why a finishing result does not match the agent's `output_schema`, if it does not.

    A plain-text agent's result passes as it is: text from `return`, or the
    value of the code of `eval_and_complete`.
    """
    agent_class = type(agent)
    if prompt.plain_text_output(agent_class):
        return None
    found = _schema.mismatch(result, agent_class.output_schema)
    if found is None:
        return None
    return _Unmatched(
        f"The result does not match the output schema: {found}. Finish with one that does."
    )


class _Unmatched(str):
    """Why a result misses the output schema, worded for the model as it is:
    the code that made it, if any, ran fine."""


def _closed(schema: Any) -> Any:
    """The schema with `additionalProperties: false` on every object, as strict
    structured output requires, so authors of an output schema need not add it."""
    if not isinstance(schema, Mapping):
        return schema
    closed = dict(schema)
    if closed.get("type") == "object" and isinstance(closed.get("properties"), Mapping):
        closed["properties"] = {name: _closed(item) for name, item in closed["properties"].items()}
        closed["additionalProperties"] = False
    if closed.get("type") == "array" and "items" in closed:
        closed["items"] = _closed(closed["items"])
    return closed


def _text_keys(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _text_keys(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_text_keys(item) for item in value]
    return value
