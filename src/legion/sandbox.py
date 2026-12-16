"""Sandboxes: where the code an agent writes is run.

A sandbox owns everything language-specific about code execution: evaluating
the code with the agent's tools as its only way out, keeping the state that
persists between executions, and telling the model the rules of the language
it writes. `PythonSandbox`, the one that ships, runs a restricted Python in
[Monty](https://github.com/pydantic/monty), an interpreter built for code
written by models: it has no filesystem, network or environment, and it runs
in a worker process of its own, so a script that loops, exhausts memory or
crashes the interpreter is stopped without touching the application.

Tool methods run in the application, on behalf of the script: its call
arrives as a message, the method runs with the caller's context variables,
and plain data goes back. One execution makes at most `max_tool_calls` tool
calls, 1,000 by default: the call past them raises `RuntimeError` in the
code without reaching the tool, and so does every call after it. At most 32
`async` calls run at once; the code may await more, and the rest start as
those finish.

To add another language, implement `Sandbox` and select it with the
`sandbox` config key.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import dataclasses
import datetime
import decimal
import enum
import functools
import inspect
import logging
import pathlib
import sys
import typing
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any, Protocol

import pydantic_monty
from pydantic_monty import (
    AsyncFunctionSnapshot,
    AsyncFutureSnapshot,
    AsyncMonty,
    ClassInstance,
    MontyClassProxy,
    MontyClassTypeProxy,
    MontyComplete,
    MontyCrashedError,
    MontyError,
    MontyRuntimeError,
    MontyStdTypeProxy,
    MontySyntaxError,
)

from . import evaluation_slots
from .tool import Tool, functions, name_of

MAX_CODE_BYTES = 64 * 1024
DEFAULT_MAX_MEMORY = 256_000_000
DEFAULT_MAX_TOOL_CALLS = 1_000

_MAX_OUTPUT_CHARACTERS = 1_000_000
# Monty counts every request the code makes of the host, and its count cannot
# be lifted. A tool call makes at most two, the call and the await that
# collects it; sleeps, awaits and undefined names get this many besides.
_MAX_OTHER_SUSPENSIONS = 100_000
_MAX_SUSPENSIONS = 2**64 - 1
_MAX_PENDING_CALLS = 1_000
_MAX_CALLS_IN_FLIGHT = 32
_KILL_GRACE_SECONDS = 5.0
_LIST_NAMES = "[*locals()]"
_logger = logging.getLogger("legion")
_LOST_VARIABLES = "[The variables of earlier executions could not be restored and were dropped.]\n"
# Plain tool methods get threads of their own, so tools that block cannot
# starve the event loop's default executor, which DNS lookups share.
_TOOL_THREADS = concurrent.futures.ThreadPoolExecutor(thread_name_prefix="legion-tool")


@dataclass(frozen=True, kw_only=True)
class Limits:
    """What one evaluation may take. `None` lifts a limit."""

    timeout: float | None = 60.0
    """Wall-clock seconds for the whole evaluation, tool calls included."""

    max_memory: int | None = DEFAULT_MAX_MEMORY
    """Bytes the code may allocate, and that the arguments of its pending
    `async` tool calls may hold on the host."""

    max_tool_calls: int | None = DEFAULT_MAX_TOOL_CALLS
    """Tool calls the code may make. The call past them raises `RuntimeError`
    in the code without reaching the tool, and so does every call after it."""


@dataclass(frozen=True)
class Evaluation:
    """The outcome of code that ran to its end.

    `value` is what the code evaluated to, `output` what it printed, and
    `bindings` the state to hand to the next evaluation of the conversation.
    """

    value: Any
    bindings: Any
    output: str = ""


class SandboxError(Exception):
    """A failed evaluation, worded for the model that wrote the code."""


class Sandbox(Protocol):
    """What a sandbox provides.

    `bindings` is the state that persists between evaluations: an opaque value
    owned by the sandbox, made of text, numbers, lists, dicts and bytes so a
    store can keep it. `None` always means a fresh state. Legion threads it
    from one evaluation to the next without looking inside, beyond
    `binding_names`.
    """

    language: str
    """The name the model is told, such as `"Python"`."""

    constraints: str
    """A Markdown bullet list of the rules the model's code must follow."""

    tool_usage: str
    """One paragraph on how code calls tools."""

    async def execute(
        self,
        code: str,
        tools: Sequence[Tool | type],
        bindings: Any,
        limits: Limits,
    ) -> Evaluation:
        """Evaluates `code` and returns its value and the new bindings.

        Each `Tool` in `tools` is callable from the code under its class
        name; any other class is a bare reference the code may pass to a
        tool. Enforcing `limits` is the sandbox's job. Raise `SandboxError`
        when the code fails or a limit is exceeded; the bindings given stand
        in that case.

        Run every tool call between `legion.evaluation_slots.tool_call_started`
        and the call of the function it returns, so a call that outlives the
        evaluation keeps its slot taken.
        """
        ...

    def binding_names(self, bindings: Any) -> Sequence[str]:
        """The names of the variables in `bindings`, shown to the model after each evaluation."""
        ...


class PythonSandbox:
    """Runs a restricted Python in Monty, one worker process per evaluation.

    State is Monty's own session dump: top-level variables, functions, classes
    and imports all persist. A dump is restored only into a session of this
    application's making; keep stored conversations where others cannot
    write, since Monty does not authenticate a dump. One written by a Monty
    release too old to read is dropped, and the model is told its variables
    are gone.

    `binary_path` pins the `monty` worker binary; without it Monty looks in
    `MONTY_BIN`, next to the interpreter and on `PATH`.
    """

    def __init__(self, *, binary_path: str | None = None) -> None:
        self._binary_path = binary_path

    language = "Python"

    constraints = """\
- The value of the last expression in your code is its result, as in a notebook cell: end with the expression you want to see. `print()` output is shown to you too.
- This is a restricted Python (the Monty interpreter), not CPython. Not supported: class inheritance (so no custom exception classes - raise built-in ones), `yield` and generator functions, `del` (use `dict.pop` or reassign), `@property`/`@staticmethod`/`@classmethod`, `async with`, `async for`, `from x import *`, and the `__len__`, `__bool__` and comparison dunders on your own classes.
- Only these modules can be imported: `asyncio` (`gather`, `sleep`, `run` only), `base64`, `bisect`, `collections` (`deque`, `Counter`, `defaultdict`, `namedtuple`), `copy`, `csv`, `dataclasses`, `datetime`, `decimal`, `fnmatch`, `functools`, `hashlib`, `itertools`, `json`, `math`, `random`, `re`, `time`, `typing`, `unicodedata`. There are no third-party packages, and no files, network or environment variables - tools are the only way to reach anything outside your code.
- Tools are objects available as globals, named after their classes. Call their methods as the source shows: `OrdersTool.track(7)` for a `def`, `await OrdersTool.track(7)` for an `async def` (`await` works at the top level). Run several `async` calls at once with `await asyncio.gather(first, second)`.
- Tool arguments and results are plain data: numbers, strings, booleans, `None`, lists, tuples, dicts, sets, bytes, dates and decimals. An object of a class you define reaches a tool as a dict of its attributes.
- Where a tool expects a class (for example `await AgentTool.call(PlannerAgent, task)`), pass the global of that name. Tools and such classes are bound afresh in every execution: refer to them by name, do not keep them in variables between executions."""  # noqa: E501

    tool_usage = (
        "Each tool below is a Python object you call from your code as `Name.method(...)`, "
        "without `self`. `await` the methods defined with `async def`."
    )

    async def execute(
        self,
        code: str,
        tools: Sequence[Tool | type] = (),
        bindings: Any = None,
        limits: Limits | None = None,
    ) -> Evaluation:
        _check(code)
        limits = limits or Limits()
        targets = {name_of(target): target for target in tools}
        wrappers = {name: ClassInstance(target) for name, target in targets.items()}
        by_id = {wrapper.id: targets[name] for name, wrapper in wrappers.items()}
        output = _Output()
        state = bindings.get("state") if isinstance(bindings, Mapping) else None

        monty_limits: dict[str, Any] = {"max_suspensions": _MAX_SUSPENSIONS}
        if limits.max_tool_calls is not None:
            suspensions = _MAX_OTHER_SUSPENSIONS + 2 * limits.max_tool_calls
            monty_limits["max_suspensions"] = min(suspensions, _MAX_SUSPENSIONS)
        if limits.timeout is not None:
            monty_limits["max_feed_duration_secs"] = limits.timeout
        if limits.max_memory is not None:
            monty_limits["max_memory"] = limits.max_memory
        kill_after = None if limits.timeout is None else limits.timeout + _KILL_GRACE_SECONDS
        drive = functools.partial(
            _drive,
            by_id=by_id,
            max_pending_bytes=limits.max_memory,
            max_tool_calls=limits.max_tool_calls,
        )

        deadline = asyncio.timeout(limits.timeout)
        try:
            async with (
                deadline,
                AsyncMonty(
                    binary_path=self._binary_path,
                    min_processes=1,
                    max_processes=1,
                    request_timeout=kill_after,
                ) as pool,
            ):
                restored = False
                if state:
                    try:
                        async with pool.checkout(
                            script_name="main.py",
                            limits=monty_limits,  # type: ignore[arg-type]
                        ) as session:
                            await session.load_session(state)
                            restored = True
                            return await _run(session, code, wrappers, drive, output, bindings)
                    except MontyError:
                        if restored:
                            raise
                        output = _Output(_LOST_VARIABLES)

                async with pool.checkout(
                    script_name="main.py",
                    limits=monty_limits,  # type: ignore[arg-type]
                ) as session:
                    return await _run(session, code, wrappers, drive, output, None)
        except TimeoutError as error:
            if not deadline.expired():
                raise _host_failure(error) from None
            raise SandboxError(_timeout_text(limits)) from None
        except MontyCrashedError as error:
            if error.timed_out:
                raise SandboxError(_timeout_text(limits)) from None
            raise SandboxError(f"evaluation process crashed: {error}") from None
        except (MontyRuntimeError, MontySyntaxError) as error:
            raise SandboxError(_failure_text(error, limits, output.text)) from None
        except MontyError as error:
            raise SandboxError(f"evaluation failed: {error}") from None
        except RecursionError:
            raise SandboxError("the result is nested too deeply to return") from None
        except SandboxError:
            raise
        except Exception as error:
            raise _host_failure(error) from None

    def binding_names(self, bindings: Any) -> Sequence[str]:
        if isinstance(bindings, Mapping):
            return list(bindings.get("names") or ())
        return []


async def _run(
    session: Any,
    code: str,
    wrappers: Mapping[str, ClassInstance],
    drive: Callable[[Any], Awaitable[Any]],
    output: _Output,
    restored: Any,
) -> Evaluation:
    snapshot = await session.feed_start(code, inputs=dict(wrappers), print_callback=output)
    value = _from_sandbox(await drive(snapshot))

    # Tools are bound afresh for every evaluation and unbound after it, so
    # the state never holds a reference to one, and their names are not
    # variables, now or after a tool is taken away.
    tool_names = sorted({*wrappers, *(restored.get("tools", ()) if restored else ())})
    unbind = "".join(f"{name} = None\n" for name in wrappers)
    try:
        names = await session.feed_run(unbind + _LIST_NAMES, print_callback=_Output())
    except MontyError:
        # The code rebound `locals`. Its effects stand, so the evaluation does
        # too, under the names known before it.
        names = restored.get("names", ()) if restored else ()
    names = [name for name in names if isinstance(name, str) and name not in tool_names]
    state = await session.dump()
    return Evaluation(value, {"state": state, "names": names, "tools": tool_names}, output.text)


class _Output:
    """Collects what the code prints, up to a cap, past which the rest is dropped."""

    def __init__(self, text: str = "") -> None:
        self.text = text
        self._full = False

    def __call__(self, stream: str, text: str) -> None:
        if self._full:
            return
        room = _MAX_OUTPUT_CHARACTERS - len(self.text)
        if len(text) > room:
            self.text += text[:room] + "\n[... further output dropped ...]\n"
            self._full = True
        else:
            self.text += text


async def _drive(
    snapshot: Any,
    *,
    by_id: Mapping[uuid.UUID, Tool | type],
    max_pending_bytes: int | None,
    max_tool_calls: int | None,
) -> Any:
    """Answers the code's requests until it completes, and returns its value.

    Monty hands control back at every call that leaves the interpreter. A
    plain tool method is run and answered on the spot. An `async` one is
    answered with a future and runs once the code awaits it, as a coroutine
    would, so the code can gather several, at most `_MAX_CALLS_IN_FLIGHT` of
    them at once. Calls the code has not awaited yet hold their arguments on
    the host, so there may be at most `_MAX_PENDING_CALLS` of them, holding
    at most `max_pending_bytes`. Past `max_tool_calls` tool calls, every call
    raises without reaching its tool. Everything the operating system would
    serve - files, the environment, imports from disk - is refused.
    """
    unstarted: dict[int, Callable[[], Awaitable[Any]]] = {}
    running: dict[int, asyncio.Future[Any]] = {}
    sleeps: set[int] = set()
    held: dict[int, int] = {}
    held_bytes = 0
    tool_calls = 0

    def start(awaited: Sequence[int]) -> None:
        in_flight = sum(
            1 for call_id, task in running.items() if call_id not in sleeps and not task.done()
        )
        for call_id in awaited:
            if call_id not in unstarted:
                continue
            if call_id not in sleeps:
                if in_flight >= _MAX_CALLS_IN_FLIGHT:
                    continue
                in_flight += 1
            # Settled inside its own task: a task that ends in SystemExit
            # re-raises it out of the event loop.
            call = unstarted.pop(call_id)()
            running[call_id] = asyncio.ensure_future(_settled(call))

    async def pending(call_id: int, call: Callable[[], Awaitable[Any]], size: int) -> Any:
        nonlocal held_bytes
        refusal = None
        if len(held) >= _MAX_PENDING_CALLS:
            refusal = f"{_MAX_PENDING_CALLS} tool calls are pending"
        elif max_pending_bytes is not None and held_bytes + size > max_pending_bytes:
            refusal = f"pending tool calls hold over {max_pending_bytes} bytes of arguments"
        if refusal is not None:
            error = RuntimeError(f"{refusal}; await some of them before making more")
            return await snapshot.resume({"exception": error})
        held[call_id] = size
        held_bytes += size
        unstarted[call_id] = call
        return await snapshot.resume({"future": ...})

    try:
        while not isinstance(snapshot, MontyComplete):
            if isinstance(snapshot, AsyncFutureSnapshot):
                awaited = list(snapshot.pending_call_ids)
                if not awaited or any(
                    call_id not in unstarted and call_id not in running for call_id in awaited
                ):
                    raise SandboxError(
                        "the code awaited a call made in an earlier execution; "
                        "a call must be awaited in the execution that makes it"
                    )
                while True:
                    start(awaited)
                    settled: dict[int, Any] = {
                        call_id: running.pop(call_id).result()
                        for call_id in awaited
                        if call_id in running and running[call_id].done()
                    }
                    if settled:
                        break
                    unfinished = [task for task in running.values() if not task.done()]
                    await asyncio.wait(unfinished, return_when=asyncio.FIRST_COMPLETED)
                for call_id in settled:
                    held_bytes -= held.pop(call_id, 0)
                snapshot = await snapshot.resume(settled)
            elif not isinstance(snapshot, AsyncFunctionSnapshot):
                # A name the code never defined: answering without a value raises NameError.
                snapshot = await snapshot.resume()
            elif snapshot.is_os_function:
                operation = str(snapshot.function_name)
                seconds = _seconds(snapshot.args)
                if operation == "system.sleep":
                    await asyncio.sleep(seconds)
                    snapshot = await snapshot.resume({"return_value": None})
                elif operation == "system.async_sleep":
                    sleep = functools.partial(asyncio.sleep, seconds)
                    sleeps.add(snapshot.call_id)
                    snapshot = await pending(snapshot.call_id, sleep, 0)
                else:
                    snapshot = await snapshot.resume_not_handled()
            else:
                target = by_id.get(snapshot.object_id)  # type: ignore[arg-type]
                name = str(snapshot.function_name)
                function = functions(target).get(name) if isinstance(target, Tool) else None
                label = f"{name_of(target)}.{name}"
                if snapshot.object_id is None:
                    error: Exception = NameError(f"name '{name}' is not defined")
                    snapshot = await snapshot.resume({"exception": error})
                elif function is None:
                    owner = name_of(target) if target is not None else "object"
                    error = AttributeError(f"'{owner}' object has no attribute '{name}'")
                    snapshot = await snapshot.resume({"exception": error})
                elif max_tool_calls is not None and tool_calls >= max_tool_calls:
                    error = RuntimeError(
                        f"{label}: this execution reached its limit of {max_tool_calls} tool "
                        "calls; narrow the query, pass a list to a function that takes one, "
                        "or split the work across executions"
                    )
                    snapshot = await snapshot.resume({"exception": error})
                else:
                    tool_calls += 1
                    arguments = _from_sandbox(list(snapshot.args), references=True)
                    keywords = _from_sandbox(dict(snapshot.kwargs), references=True)
                    if inspect.iscoroutinefunction(function):
                        call = functools.partial(_call, function, label, arguments, keywords)
                        size = _size(arguments) + _size(keywords)
                        snapshot = await pending(snapshot.call_id, call, size)
                    else:
                        call = _call(function, label, arguments, keywords)
                        snapshot = await snapshot.resume(await _settled(call))
        return snapshot.output
    finally:
        for task in running.values():
            task.cancel()


async def _call(function: Any, label: str, arguments: list[Any], keywords: dict[str, Any]) -> Any:
    try:
        inspect.signature(function).bind(*arguments, **keywords)
    except TypeError as error:
        raise TypeError(f"{label}() {error}") from None

    finished = evaluation_slots.tool_call_started(label)
    if inspect.iscoroutinefunction(function):
        try:
            result = await function(*arguments, **keywords)
        finally:
            finished()
    else:
        call = functools.partial(contextvars.copy_context().run, function, *arguments, **keywords)
        try:
            thread = _TOOL_THREADS.submit(call)
        except BaseException:
            finished()
            raise
        # The thread runs on when the evaluation stops awaiting it, so the
        # call ends only when the thread returns.
        thread.add_done_callback(lambda _thread: finished())
        result = await asyncio.wrap_future(thread)
    return _to_sandbox(result)


async def _settled(call: Awaitable[Any]) -> Any:
    """A finished tool call as Monty takes it: its value, or the exception to raise in the code."""
    try:
        return {"return_value": await call}
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise
        # The tool cancelled itself; the evaluation was not asked to stop.
        return {"exception": RuntimeError("the call was cancelled")}
    except BaseException as error:
        # SystemExit and the like too: a tool wrapping a CLI parser must not
        # end the application.
        return {"exception": _deliverable(error)}


_KNOWN_EXCEPTIONS = {name for name in typing.get_args(pydantic_monty.ExcType) if "." not in name}


def _deliverable(error: BaseException) -> Exception:
    """The exception as the code can catch it.

    The interpreter knows the built-in exception classes. Any other class
    would arrive as a bare `Exception` and lose its name, so it is delivered
    as a `RuntimeError` that carries the name in its message, as are the
    ones that are not errors, such as `SystemExit`.
    """
    kind = type(error)
    if (
        isinstance(error, Exception)
        and kind.__module__ == "builtins"
        and kind.__name__ in _KNOWN_EXCEPTIONS
    ):
        return error
    detail = str(error)
    return RuntimeError(f"{kind.__name__}: {detail}" if detail else kind.__name__)


def _to_sandbox(value: Any) -> Any:
    """A tool result as the data the code receives.

    Containers, dates and decimals cross as they are. Dataclasses and models
    become dicts and a few common scalar types become text or numbers.
    Callables are dropped, so a result never hands the code something of the
    host's to call. Any other object raises `TypeError`.
    """
    if isinstance(value, enum.Enum):
        return _to_sandbox(value.value)
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, Mapping):
        return {_to_sandbox(key): _to_sandbox(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_sandbox(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_sandbox(item) for item in value)
    if isinstance(value, Set):
        items = (_to_sandbox(item) for item in value)
        return frozenset(items) if isinstance(value, frozenset) else set(items)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _to_sandbox(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(
        value,
        (datetime.datetime, datetime.date, datetime.time, datetime.timedelta, decimal.Decimal),
    ):
        return value
    if isinstance(value, (uuid.UUID, pathlib.PurePath)):
        return str(value)
    if isinstance(value, bytearray):
        return bytes(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _to_sandbox(model_dump())
    if callable(value):
        return None
    raise TypeError(
        f"a {type(value).__name__} cannot cross into the sandbox; a tool returns plain data"
    )


def _from_sandbox(value: Any, *, references: bool = False) -> Any:
    """A value the code produced, as plain data for a tool or the application.

    An instance of a class the code defined arrives as a dict of its
    attributes; a reference to a type or function of the interpreter, which
    means nothing outside it, as its name. So do the host's own objects the
    code was handed, tools and the classes it may pass to a tool, except
    that with `references` such a class stays itself, for the tool that
    takes it: a tool never receives another tool, and the application never
    receives either.
    """

    def convert(item: Any) -> Any:
        return _from_sandbox(item, references=references)

    if isinstance(value, MontyClassProxy):
        return {name: convert(item) for name, item in value.attributes.items()}
    if isinstance(value, (MontyStdTypeProxy, MontyClassTypeProxy)):
        return value.name
    if isinstance(value, Tool):
        return name_of(value)
    if isinstance(value, type):
        return value if references else name_of(value)
    if isinstance(value, dict):
        return {convert(key): convert(item) for key, item in value.items()}
    if isinstance(value, list):
        return [convert(item) for item in value]
    if isinstance(value, tuple):
        return tuple(convert(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return type(value)(convert(item) for item in value)
    return value


def _size(value: Any) -> int:
    """The bytes `value` takes on the host: `sys.getsizeof` of every object it
    holds, which counts a container's slots as well as its own header."""
    total = 0
    stack = [value]
    while stack:
        item = stack.pop()
        total += sys.getsizeof(item)
        if isinstance(item, Mapping):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            stack.extend(item)
    return total


def _check(code: Any) -> None:
    if not isinstance(code, str):
        raise SandboxError(f"code must be a string, got: {code!r}")
    if len(code.encode("utf-8", "replace")) > MAX_CODE_BYTES:
        raise SandboxError(f"code exceeds maximum size of {MAX_CODE_BYTES} bytes")


def _seconds(arguments: Sequence[Any]) -> float:
    seconds = arguments[0] if arguments else 0
    return max(float(seconds), 0.0) if isinstance(seconds, (int, float)) else 0.0


def _host_failure(error: Exception) -> SandboxError:
    """A fault in answering the code's requests. The agent survives it; the evaluation does not."""
    _logger.error("an evaluation failed on the host side", exc_info=error)
    return SandboxError(f"evaluation failed on the host side: {error!r}")


def _timeout_text(limits: Limits) -> str:
    return f"evaluation timed out after {limits.timeout:g} seconds and was stopped"


def _failure_text(error: MontyRuntimeError | MontySyntaxError, limits: Limits, printed: str) -> str:
    raised = error.exception()
    message = str(raised)
    if isinstance(raised, TimeoutError) and "time limit exceeded" in message:
        return _timeout_text(limits)
    if isinstance(raised, MemoryError) and "memory limit exceeded" in message:
        return "evaluation exceeded the memory limit and was stopped"
    text = error.display()
    if printed:
        text += f"\n\nOutput before the error:\n{printed}"
    return text
