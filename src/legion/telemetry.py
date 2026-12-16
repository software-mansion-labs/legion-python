"""Events Legion emits while agents run, and a logger for them.

Handlers are called in the task that emits, with the event name, a dict of
measurements and a dict of metadata:

    def handler(event: str, measurements: dict, metadata: dict) -> None: ...

    telemetry.attach("my-metrics", ["legion.llm.request.stop"], handler)

Every event carries `agent_id`, and `parent_agent_id` for a sub-agent, when it
is emitted inside an agent.

Agent lifecycle
  - `legion.agent.started`, `legion.agent.stopped` - metadata `agent` (the class)

Spans. Each emits `.start`, then `.stop` or `.exception`; `.stop` and
`.exception` measure `duration` in seconds, and `.exception` adds `error`.
  - `legion.agent.message` - one turn. Metadata `agent`, `message`; stop adds
    `iterations`, `status` (`"ok"` or `"cancel"`), `result` and `bindings`
  - `legion.iteration` - one step of a turn. Metadata `agent`, `iteration`;
    stop adds `action`
  - `legion.llm.request` - metadata `agent`, `model`, `message_count`,
    `iteration`; stop adds `object` or `error`, and `usage` when a response
    was received
  - `legion.sandbox.eval` - metadata `agent`, `code`; stop adds `success` and
    `result` or `error`
  - `legion.mcp.call` - one `repl` or `help` call of an MCP server. Metadata
    `agent`, `session_id`, and `code` or `tool`; stop adds `success` and `error`

Single events
  - `legion.eval_guard.denied` - metadata `agent`, `guard`, `code`, `reason`
  - `legion.rate_limit.exceeded` - metadata `agent`, `identity`, `policy`,
    `usage`, `violations`
  - `legion.sandbox.tool_calls_overdue` - once per evaluation whose tool
    calls still run `sandbox_timeout` seconds after it ended, holding its
    evaluation slot (see `legion.evaluation_slots`). Measures `tool_calls`,
    how many still run; metadata `agent` and `running`, as
    `{"OrdersTool.track": 2}`
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

Handler = Callable[[str, dict[str, Any], dict[str, Any]], None]

_logger = logging.getLogger("legion")
_handlers: dict[str, tuple[frozenset[str], Handler]] = {}

_DEFAULT_LOGGER = "legion-default-logger"
_OVERDUE = "legion.sandbox.tool_calls_overdue"
_CATEGORIES = {
    "agent": ["legion.agent.started", "legion.agent.stopped"],
    "message": ["legion.agent.message"],
    "iteration": ["legion.iteration"],
    "llm": ["legion.llm.request"],
    "sandbox": ["legion.sandbox.eval", _OVERDUE],
    "mcp": ["legion.mcp.call"],
}
_SINGLE_EVENTS = {"legion.agent.started", "legion.agent.stopped", _OVERDUE}

Category = Literal["agent", "message", "iteration", "llm", "sandbox", "mcp"]


def attach(handler_id: str, events: Iterable[str], handler: Handler) -> None:
    """Calls `handler` for each of `events` until `detach(handler_id)`."""
    _handlers[handler_id] = (frozenset(events), handler)


def detach(handler_id: str) -> None:
    _handlers.pop(handler_id, None)


def emit(
    event: str, measurements: Mapping[str, Any] | None = None, metadata: Mapping[str, Any] = {}
) -> None:
    """Emits one event. A handler that raises is logged and does not stop the caller."""
    if not _handlers:
        return
    full_metadata = _with_agent_ids(metadata)
    for names, handler in list(_handlers.values()):
        if event in names:
            try:
                handler(event, dict(measurements or {}), dict(full_metadata))
            except Exception:
                _logger.exception("telemetry handler failed for %s", event)


@contextmanager
def span(event: str, metadata: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Emits `.start`, then `.stop` with what the block added to the yielded dict."""
    start_metadata = _with_agent_ids(metadata)
    emit(f"{event}.start", {"system_time": time.time()}, start_metadata)
    started = time.monotonic()
    extra: dict[str, Any] = {}
    try:
        yield extra
    except BaseException as error:
        duration = time.monotonic() - started
        emit(f"{event}.exception", {"duration": duration}, {**start_metadata, "error": error})
        raise
    emit(f"{event}.stop", {"duration": time.monotonic() - started}, {**start_metadata, **extra})


def attach_default_logger(
    *, level: int = logging.INFO, events: Literal["all"] | Iterable[Category] = "all"
) -> None:
    """Logs events to the `legion` logger in a readable form.

    It logs the full code of every evaluation and the first 80 characters of
    each message, so user data can end up in your logs. `events` narrows the
    output to some of `"agent"`, `"message"`, `"iteration"`, `"llm"`,
    `"sandbox"` and `"mcp"`.
    """
    categories = list(_CATEGORIES) if events == "all" else list(events)
    names: list[str] = []
    for category in categories:
        for name in _CATEGORIES[category]:
            if name in _SINGLE_EVENTS:
                names.append(name)
            else:
                names.extend(f"{name}.{phase}" for phase in ("start", "stop", "exception"))

    def log(event: str, measurements: dict[str, Any], metadata: dict[str, Any]) -> None:
        line = _describe(event, measurements, metadata)
        failed = (
            event.endswith(".exception") or metadata.get("success") is False or event == _OVERDUE
        )
        marker = "|>" if metadata.get("parent_agent_id") else "| "
        _logger.log(
            logging.WARNING if failed else level,
            "%s %s %s",
            marker,
            metadata.get("agent_id") or "-",
            line,
        )

    attach(_DEFAULT_LOGGER, names, log)


def detach_default_logger() -> None:
    detach(_DEFAULT_LOGGER)


def _with_agent_ids(metadata: Mapping[str, Any]) -> dict[str, Any]:
    from .agent import current_agent

    full = dict(metadata)
    agent = current_agent()
    if agent is not None:
        full.setdefault("agent_id", agent.agent_id)
        if agent.parent_agent_id is not None:
            full.setdefault("parent_agent_id", agent.parent_agent_id)
    return full


def _describe(event: str, measurements: dict[str, Any], metadata: dict[str, Any]) -> str:
    name = event.removeprefix("legion.")
    agent = getattr(metadata.get("agent"), "__name__", "")
    duration = measurements.get("duration")
    took = f" {duration * 1000:.0f}ms" if duration is not None else ""

    if name.endswith(".exception"):
        return f"{name} {agent} {metadata.get('error')!r}{took}"
    if name == "agent.message.start":
        message = metadata.get("message")
        preview = message[:80] if isinstance(message, str) else repr(message)[:80]
        return f"message.start {agent} {preview!r}"
    if name == "agent.message.stop":
        return f"message.stop {agent} iterations={metadata.get('iterations')}{took}"
    if name == "iteration.start":
        return f"  iteration.start {agent} #{metadata.get('iteration')}"
    if name == "iteration.stop":
        return (
            f"  iteration.stop {agent} #{metadata.get('iteration')} "
            f"action={metadata.get('action')}{took}"
        )
    if name == "llm.request.start":
        return f"    llm.start {metadata.get('model')} messages={metadata.get('message_count')}"
    if name == "llm.request.stop":
        return f"    llm.stop {metadata.get('model')}{took}"
    if name in ("sandbox.eval.start", "mcp.call.start") and "code" in metadata:
        code = "\n".join(f"      {line}" for line in str(metadata["code"]).split("\n"))
        return f"    {name}\n{code}"
    if name == "mcp.call.start":
        return f"mcp.call.start {agent} help {metadata.get('tool') or '(every tool)'}"
    if name in ("sandbox.eval.stop", "mcp.call.stop"):
        if metadata.get("success"):
            return f"    {name} ok{took}"
        return f"    {name} error{took}\n      {metadata.get('error')}"
    if name == "sandbox.tool_calls_overdue":
        running = " ".join(f"{label}={calls}" for label, calls in metadata["running"].items())
        return f"    {name} {agent} {running}"
    return f"{name} {agent}".rstrip()
