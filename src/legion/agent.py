"""Agents: what they are made of and how they run."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import datetime
import json
import logging
import secrets
import time
import warnings
import weakref
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol, Self

from . import config as configuration
from . import evaluation, executor, llm, prompt, rate_limiter, telemetry, vault
from .config import Config
from .errors import (
    AgentClassMismatch,
    AlreadyStarted,
    Cancelled,
    ClaimedElsewhere,
    EvalError,
    NotRecoverable,
    NotRunning,
    RateLimited,
    RateLimitExceeded,
)
from .messages import Message, now, truncate, user_content
from .rate_limiter import RateLimit, ResolvedRateLimit, Rule
from .store import ConversationState, ExecutorState, Payload, Store, persistence_frequency
from .tool import Tool, name_of

_logger = logging.getLogger("legion")

_current: contextvars.ContextVar[Agent | None] = contextvars.ContextVar(
    "legion_agent", default=None
)
_agents: dict[str, Agent] = {}
_classes: weakref.WeakValueDictionary[str, type[Agent]] = weakref.WeakValueDictionary()
_background: set[asyncio.Task[Any]] = set()

StartMode = Literal["normal", "resume", "recover"]

# What the model reads where a turn ended without an answer, so that neither it
# nor a resume or recovery takes the request up again.
_REQUEST_CANCELLED = (
    "This request was cancelled before it finished. Do not continue it unless you are asked again."
)
_CODE_CANCELLED = (
    "The code above was stopped before it finished, because the request was cancelled. What it "
    "already did stands; its variables were discarded and do not exist. Do not run it again "
    "unless you are asked."
)
_REQUEST_INTERRUPTED = (
    "This request was interrupted before it finished. Do not continue it unless you are asked "
    "again."
)


class Agent:
    """Base class for agents.

    Subclass it; the docstring is the agent's job description, which its
    model reads:

        class SupportAgent(Agent):
            "Helps a signed-in customer with their orders."

            tools = [OrdersTool]

    Everything else is optional:

    - `tools` - `Tool` classes, or instances for tools that take options, such
      as `AgentTool(agents=[...])`. Generated code reaches a tool by its class
      name, so two tools of one name, or one named `Help`, draw a warning.
    - `config` - a dict of `legion.Config` fields for this agent, over the
      defaults of `legion.configure` and under the options given to `start`.
    - `output_schema` - a JSON Schema for the result the model returns.
      Defaults to a string: text from `return`, or the value of the code of
      `eval_and_complete` as it is. A result that does not match another
      schema is a failed step, retried like failed code. The check covers
      `type`, `enum`, `const`, `properties`, `required`,
      `additionalProperties`, `items`, `anyOf`, `oneOf`, checked as `anyOf`,
      and `$ref`s into `$defs`. `patternProperties` is not checked: in a
      schema that has it, keys outside `properties` pass.
    - `action_types` - the actions the model may answer with. Defaults to all
      four; `("return", "done")` makes an agent that never runs code, and
      that refuses `eval`, so it cannot be served over MCP.
    - `system_prompt` - text that replaces the generated system prompt. Used
      when the application drives the agent; over MCP the instructions are
      always generated.

    A running agent is an instance of the class, made by `legion.start` or
    `legion.execute`. It handles one request at a time, in the order they
    arrive, and keeps the conversation between them.
    """

    tools: ClassVar[Sequence[Tool | type[Tool]]] = ()
    config: ClassVar[Mapping[str, Any]] = {}
    output_schema: ClassVar[Mapping[str, Any]] = {"type": "string"}
    action_types: ClassVar[Sequence[str]] = executor.ACTIONS
    system_prompt: ClassVar[str | None] = None

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        if not (cls.__doc__ or "").strip():
            raise TypeError(f"{cls.__qualname__} must have a docstring: it is the agent's prompt")
        _classes[class_name(cls)] = cls

        names = [name_of(tool) for tool in cls.tools] + ["Help"]
        for name in sorted({name for name in names if names.count(name) > 1}):
            warnings.warn(
                f"{cls.__qualname__} lists tools with the same name {name}. "
                "Only one of them is reachable from generated code.",
                stacklevel=2,
            )

    def __init__(self, started: _Start) -> None:
        self.agent_id: str = started.agent_id
        self.parent_agent_id: str | None = started.parent.agent_id if started.parent else None
        self.store: Store | None = started.store
        self.rate_limit: ResolvedRateLimit = started.rate_limit
        self.effective_config: Config = started.config
        self.resolved_tools: tuple[Tool, ...] = resolve_tools(type(self))
        self.sub_agents: dict[str, Agent] = {}

        self._owner: Agent | None = None
        self._messages: list[Message] = []
        self._bindings: Any = None
        self._base_bindings: Any = None
        self._usage: list[dict[str, Any]] | None = None
        self._frequency = persistence_frequency(started.store)
        self._queue: asyncio.Queue[_Request | None] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._in_flight: _Request | None = None
        self._announced = False
        self._stopped = asyncio.Event()
        self._failure: BaseException | None = None
        self._vault: Mapping[str, Any] = {}
        self._mode: StartMode = "normal"
        self._cancelled = False
        self._caller_owned = False
        self._claims = 0
        self._eval_history: int | None = None

    @property
    def running(self) -> bool:
        return not self._stopped.is_set()

    @property
    def messages(self) -> list[Message]:
        """The conversation so far, system prompt first."""
        return list(self._messages)

    async def call(self, message: Any) -> Any:
        """Sends a message and waits for the agent's answer.

        `message` is text, an `Image`, or a list of `Text` and `Image` parts;
        anything else is sent as its `repr`. Returns the result of the turn:
        text, or a value matching the agent's `output_schema`, or `None` when
        the model finished without one. Raises a `Cancelled` subclass when the
        turn ends without an answer: `MaxIterationsReached`,
        `MaxRetriesReached` or `RateLimited`. Raises before sending anything
        when the agent's model cannot be reached at all (see
        `legion.llm.resolve`): `ValueError` for a malformed model string,
        `LookupError` for an unknown provider, `ImportError` when the
        provider's SDK is not installed, and the SDK's own error, such as
        `openai.OpenAIError` for missing credentials. Raises
        `ClaimedElsewhere`, with nothing appended or saved, when the store
        claims ids across processes and another process is running a turn of
        the conversation.

        A call waits its turn behind the requests before it. One whose caller
        gives up while it waits never runs; one already running finishes.
        """
        return await self._submit("message", message, wait=True)

    def cast(self, message: Any) -> None:
        """Sends a message without waiting for the answer.

        Raises, like `call`, when the agent's model cannot be reached at all.
        """
        self._submit("message", message, wait=False)

    async def eval(
        self,
        code: str,
        *,
        vault: Mapping[str, Any] | None = None,
        require_agent: type[Agent] | None = None,
        exclude_tools: Sequence[type[Tool]] | Callable[[Tool], bool] = (),
        _slot: _EvaluationSlot | None = None,
    ) -> str:
        """Runs `code` in the agent's sandbox and returns what its model would read.

        This is the agent without its model. Nothing is sent to an LLM: the
        code is taken as the agent's own step and evaluated with its tools,
        limits, eval guard and variables, then appended to the conversation
        and saved like a turn. It is what the MCP server runs for a host's
        model, and what a console or a test can use to drive an agent by
        hand. Variables persist between calls unless `binding_scope` is
        `"iteration"`, and the model's next turn sees them whatever the scope.

        Returns the formatted result. Raises `EvalError`, whose message is the
        text the code's author should read, when the code was refused or
        failed, or when the step could not be saved after it ran; and
        `RateLimited` when a rate limit denied the call before it ran. The
        sub-agents code starts are stopped when it fails or its step cannot be
        saved, as their ids went with its variables.

        - `vault` - values put in the vault for this call only
        - `require_agent` - refuses the call unless the agent is of this class
        - `exclude_tools` - tool classes left out for this call only, or a
          function given each tool that returns `True` for those to leave out
        """
        if not isinstance(code, str):
            raise TypeError(f"expected code to be a string, got: {code!r}")
        options = _EvalOptions(dict(vault or {}), require_agent, exclude_tools, _slot)
        return await self._submit("eval", code, options, wait=True)

    async def stop(self) -> None:
        """Stops the agent after the requests already sent to it, and waits for that."""
        if self.running:
            self._queue.put_nowait(None)
        await self._stopped.wait()

    def cancel(self) -> None:
        """Stops the agent at once, in the middle of a turn if it is in one.

        The turn is closed: the steps it finished and what it spent are saved,
        with a note telling the model the request was cancelled, and it is
        marked idle, so neither `resume` nor recovery runs it again and the
        next turn's model does not carry it on. If that closing save fails,
        the error is logged and the row keeps what the store last had, so
        `resume` or recovery can run the turn again. An agent stopped any other
        way mid-turn, as by its event loop shutting down, leaves the turn
        running for them to finish, unless its caller owns it: an agent
        `execute` started, or one used as an `async with` block, ends its turn
        this way however it is cancelled, whichever of its caller and itself
        the cancellation reaches first. A save under way when the cancellation
        lands is finished first, so the agent stops once the store agrees.
        """
        self._cancelled = True
        if self._task is not None:
            self._task.cancel()

    async def wait(self) -> None:
        """Waits until the agent has stopped, and raises what made it fail, if anything did."""
        await self._stopped.wait()
        if self._failure is not None:
            raise self._failure

    async def __aenter__(self) -> Self:
        self._caller_owned = True
        return self

    async def __aexit__(self, *exception: object) -> None:
        if exception[0] is None:
            await self.stop()
        else:
            self.cancel()
            await self._stopped.wait()

    def __repr__(self) -> str:
        state = "running" if self.running else "stopped"
        return f"<{type(self).__name__} {self.agent_id!r} {state}>"

    def _submit(self, kind: str, payload: Any, options: Any = None, *, wait: bool) -> Any:
        if not self.running:
            raise NotRunning(f"{self!r} has stopped")
        if kind == "message":
            llm.resolve(self.effective_config.model)
        reply = asyncio.get_running_loop().create_future() if wait else None
        self._queue.put_nowait(_Request(kind, payload, options, reply, contextvars.copy_context()))
        return reply

    async def _serve(self, finish: bool, executor_state: ExecutorState | None) -> None:
        _current.set(self)
        vault.merge(self._vault)
        try:
            if finish:
                try:
                    with contextlib.suppress(Cancelled):
                        await self._run_turn(executor_state)
                finally:
                    await self._release()
            if self._mode == "recover":
                return

            idle_timeout = self.effective_config.idle_timeout
            while True:
                try:
                    async with asyncio.timeout(idle_timeout):
                        request = await self._queue.get()
                except TimeoutError:
                    return
                if request is None:
                    return
                if request.reply is not None and request.reply.cancelled():
                    continue
                self._in_flight = request
                try:
                    # Each request runs in the context of the code that sent it,
                    # so its tools act for that caller, not for whoever started
                    # the agent.
                    result = await asyncio.get_running_loop().create_task(
                        self._handle(request), context=request.context
                    )
                except (Cancelled, ClaimedElsewhere, EvalError) as error:
                    request.fail(error)
                else:
                    request.succeed(result)
                self._in_flight = None
        except asyncio.CancelledError:
            raise
        except Exception as error:
            # Memory and store no longer agree, so the agent stops; a start
            # under the same id continues from what the store holds.
            self._failure = error
            if self._in_flight is None or self._in_flight.reply is None:
                _logger.exception("%r failed and stopped", self)
        finally:
            self._close()

    def _close(self) -> None:
        if self._stopped.is_set():
            return
        self._stopped.set()
        if _agents.get(self.agent_id) is self:
            del _agents[self.agent_id]
        if self._owner is not None:
            self._owner.sub_agents.pop(self.agent_id, None)
        for sub_agent in list(self.sub_agents.values()):
            sub_agent.cancel()
        # Claims still held belong to a start that failed or to a turn whose
        # task was cancelled before its first step, neither of which released them.
        while self._claims:
            self._claims -= 1
            _in_background(self._store_release())

        reason = self._failure or NotRunning(f"{self!r} stopped before it answered")
        if self._in_flight is not None:
            self._in_flight.fail(reason)
        while not self._queue.empty():
            waiting = self._queue.get_nowait()
            if waiting is not None:
                waiting.fail(reason)
        if self._announced:
            telemetry.emit("legion.agent.stopped", {"system_time": time.time()}, self._metadata())

    def _metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {"agent": type(self), "agent_id": self.agent_id}
        if self.parent_agent_id is not None:
            metadata["parent_agent_id"] = self.parent_agent_id
        return metadata

    async def _handle(self, request: _Request) -> Any:
        _current.set(self)
        vault.merge(self._vault)
        if request.kind == "eval":
            return await self._handle_eval(request.payload, request.options)
        return await self._handle_message(request.payload)

    async def _handle_message(self, message: Any) -> Any:
        await self._claim()
        try:
            await self._enforce(self.rate_limit.rules)
            content = user_content(message, self.effective_config.max_message_length)
            self._messages.append(Message("user", content))
            # Saved before the turn runs, so views built on the store show the
            # message without waiting for the answer.
            try:
                await self._save(conversation_state=self._snapshot(), status="running")
            except BaseException as error:
                if self._final(error):
                    unstarted = executor.Turn(
                        messages=list(self._messages), bindings=self._bindings
                    )
                    await self._close_turn(unstarted, self._bindings)
                raise
            return await self._run_turn(None)
        finally:
            await self._release()

    async def _run_turn(self, executor_state: ExecutorState | None) -> Any:
        conversation_scope = self.effective_config.binding_scope == "conversation"
        # What the turn goes back to when it ends, unless variables outlive
        # turns: a new turn starts from it, a resumed turn's checkpoint saved it.
        base = self._base_bindings if executor_state is not None else self._bindings

        async def save_step(
            messages: Sequence[Message],
            bindings: Any,
            state: ExecutorState,
            turn_usage: Sequence[dict[str, Any]],
        ) -> None:
            snapshot = ConversationState(tuple(messages[1:]), bindings, base, state)
            await self._save(conversation_state=snapshot, usage=self._with_usage(turn_usage))

        checkpoint = save_step if self._frequency == "step" else None

        sub_agents_before = set(self.sub_agents)
        metadata = {"agent": type(self), "message": self._messages[-1].content}
        progress = executor.Turn(messages=list(self._messages), bindings=self._bindings)
        try:
            with telemetry.span("legion.agent.message", metadata) as stop:
                before = sum(1 for message in self._messages if message.type == "assistant")
                turn = await executor.run(
                    self,
                    self._messages,
                    self._bindings,
                    executor_state,
                    checkpoint,
                    progress=progress,
                )
                after = sum(1 for message in turn.messages if message.type == "assistant")
                stop.update(
                    iterations=after - before,
                    status="cancel" if turn.cancelled else "ok",
                    result=turn.cancelled.reason if turn.cancelled else turn.value,
                    bindings=turn.bindings,
                )
        except BaseException as error:
            if self._final(error):
                bindings = progress.bindings if conversation_scope else base
                await self._close_turn(progress, bindings)
            else:
                await self._save_cut_short(progress.usage, idle=False)
            raise

        if not conversation_scope:
            self._stop_sub_agents_since(sub_agents_before)

        self._messages = turn.messages
        self._bindings = turn.bindings if conversation_scope else base
        self._usage = self._with_usage(turn.usage)
        await self._save_through_cancellation(
            conversation_state=self._snapshot(), status="idle", usage=self._usage
        )

        if turn.cancelled is not None:
            raise turn.cancelled
        return turn.value

    async def _handle_eval(self, code: str, options: _EvalOptions) -> str:
        config = self.effective_config
        agent_class = type(self)
        self._refuse_eval(code, options)
        slot = options.slot
        if slot is not None and not await slot.take():
            raise EvalError("The call was given up before its code ran.")
        try:
            await self._enforce(self.rate_limit.rules)

            if callable(options.exclude_tools):
                excluded = [tool for tool in self.resolved_tools if options.exclude_tools(tool)]
            else:
                classes = tuple(options.exclude_tools)
                excluded = [tool for tool in self.resolved_tools if isinstance(tool, classes)]

            action = {"action": "eval_and_continue", "code": code}
            failed = False
            sub_agents_before = set(self.sub_agents)
            with vault.scope(options.vault):
                try:
                    result = await evaluation.run(
                        self, code, self._bindings, action="eval_and_continue", excluded=excluded
                    )
                except EvalError as error:
                    failed = True
                    bindings = self._bindings
                    text = truncate(evaluation.format_error(error), config.max_message_length)
                except BaseException:
                    await self._save_cut_short([{"at": now(), "evals": 1}], idle=True)
                    raise
                else:
                    bindings = None if config.binding_scope == "iteration" else result.bindings
                    text = evaluation.format_result(result, bindings, self)
        finally:
            if slot is not None:
                slot.give_back()

        entry = {"at": now(), "evals": 1, "message_index": len(self._messages) - 1}
        messages = [
            *self._messages,
            Message("assistant", json.dumps(action)),
            Message("error" if failed else "eval_result", text),
        ]
        usage = None if self._usage is None else [*self._usage, entry]
        if self._eval_history is not None:
            dropped = max(0, len(messages) - 1 - self._eval_history)
            if dropped:
                messages = [messages[0], *messages[1 + dropped :]]
                usage = None if usage is None else [_shifted(item, dropped) for item in usage]

        # Saved once, after it ran, and never as running: recovery would finish
        # a running row through the model's loop, which a conversation driven
        # by an outside model does not have.
        try:
            await self._save(
                conversation_state=ConversationState(tuple(messages[1:]), bindings),
                status="idle",
                usage=usage,
            )
        except Exception:
            _logger.exception("%s could not save an eval step", agent_class.__name__)
            # The evaluation still counts: its entry, naming no message, is kept
            # for the next save that succeeds. A limiter may have marked the
            # row running; this frees the slot if the store answers again.
            with contextlib.suppress(Exception):
                await self._save(status="idle")
            if self._usage is not None:
                self._usage.append({**entry, "message_index": None})
            self._stop_sub_agents_since(sub_agents_before)
            raise EvalError(
                "The code ran, but the step could not be saved. Its effects stand; "
                "its variables were discarded and do not exist."
            ) from None

        self._messages, self._bindings, self._usage = messages, bindings, usage
        if failed:
            raise EvalError(text)
        return text

    def _stop_sub_agents_since(self, before: Set[str]) -> None:
        """Stops the sub-agents whose ids are not in `before`: those started by
        code whose variables, which held their ids, were discarded."""
        for agent_id, sub_agent in list(self.sub_agents.items()):
            if agent_id not in before:
                sub_agent.cancel()

    def _refuse_eval(self, code: str, options: _EvalOptions) -> None:
        agent_class = type(self)
        max_length = self.effective_config.max_message_length
        required = options.require_agent or agent_class

        if not {"eval_and_continue", "eval_and_complete"} & set(agent_class.action_types):
            raise EvalError(
                f"{agent_class.__name__} runs no code: its action_types allow no evaluation"
            )
        if required is not agent_class:
            raise EvalError(
                f"This call requires {required.__name__}; "
                f"the agent it reached is {agent_class.__name__}"
            )
        try:
            size = len(code.encode("utf-8"))
        except UnicodeEncodeError:
            raise EvalError("The code is not valid UTF-8") from None
        # The code is kept as a message of the conversation, so it is held to
        # the same limit as any other.
        if max_length is not None and size > max_length:
            raise EvalError(
                f"The code is {size} bytes, over the {max_length} byte limit; send less at a time"
            )

    async def _enforce(self, rules: Sequence[Rule]) -> None:
        limiter = self.rate_limit.limiter
        if limiter is None or not rules:
            return
        try:
            await limiter.enforce(self.agent_id, rules)
        except RateLimitExceeded as error:
            telemetry.emit(
                "legion.rate_limit.exceeded",
                {"system_time": time.time()},
                {
                    **self._metadata(),
                    "identity": error.identity,
                    "policy": error.policy,
                    "usage": error.usage,
                    "violations": error.violations,
                },
            )
            raise RateLimited(error.violations) from None

    async def _claim(self) -> None:
        """Claims the agent's id for a turn or a start, when its store claims ids."""
        claim = getattr(self.store, "claim", None)
        if claim is None:
            return
        claiming = asyncio.ensure_future(claim(self.agent_id))
        try:
            claimed = await asyncio.shield(claiming)
        except asyncio.CancelledError:
            # The claim may still be granted after its caller gave up on it.
            claiming.add_done_callback(self._release_unwanted)
            raise
        if not claimed:
            raise ClaimedElsewhere(self.agent_id)
        self._claims += 1

    async def _release(self) -> None:
        if self._claims:
            self._claims -= 1
            await asyncio.shield(self._store_release())

    async def _store_release(self) -> None:
        release = getattr(self.store, "release", None)
        if release is not None:
            await release(self.agent_id)

    def _release_unwanted(self, claiming: asyncio.Future[Any]) -> None:
        if not claiming.cancelled() and claiming.exception() is None and claiming.result():
            _in_background(self._store_release())

    async def _save(self, **fields: Any) -> None:
        if self.store is not None:
            await self.store.save(Payload(agent_id=self.agent_id, **fields))

    async def _save_through_cancellation(self, **fields: Any) -> None:
        """Saves `fields` to the end through any cancellation, then raises the
        first: a save cut off half-way leaves the store not knowing whether it
        happened, and the agent stops and gives back its claim only after it.
        A save is an upsert, so one that a shutdown cancels, even before it has
        begun, is made once more in a task of its own, which that shutdown
        does not know of."""
        saving = asyncio.ensure_future(self._save(**fields))
        retried = False
        cancellation: asyncio.CancelledError | None = None
        while True:
            try:
                await asyncio.shield(saving)
                break
            except asyncio.CancelledError as error:
                cancellation = cancellation or error
                if saving.cancelled() and not retried:
                    retried = True
                    saving = asyncio.ensure_future(self._save(**fields))
                elif saving.done():
                    raise
        if cancellation is not None:
            raise cancellation

    def _final(self, error: BaseException) -> bool:
        """Whether `error` ends the turn under way for good: any error once the
        agent was cancelled, and a cancellation of an agent its caller owns.
        Read where the turn stops, not where the cancellation came from, so the
        order in which a shutdown cancels the caller and the agent does not matter."""
        return self._cancelled or (self._caller_owned and isinstance(error, asyncio.CancelledError))

    async def _close_turn(self, progress: executor.Turn, bindings: Any) -> None:
        """Saves a turn that was cut off for good as over: the steps it finished,
        without its checkpoint, and a note telling the model the request was
        dropped. Its usage entries name the messages they produced."""
        messages = progress.messages
        note = _CODE_CANCELLED if messages[-1].type == "assistant" else _REQUEST_CANCELLED
        self._messages = [*messages, Message("error", note)]
        self._bindings = bindings
        self._usage = self._with_usage(progress.usage)
        try:
            await self._save_through_cancellation(
                conversation_state=self._snapshot(), status="idle", usage=self._usage
            )
        except Exception:
            _logger.exception("%r could not save the turn it cancelled", self)

    async def _save_cut_short(self, spent: Sequence[dict[str, Any]], *, idle: bool) -> None:
        """Saves what a turn or an evaluation that did not finish spent, so rate
        limits count it; `idle` also marks it so nothing runs it again.

        Its messages are not saved, so its usage entries name none.
        """
        fields: dict[str, Any] = {"status": "idle"} if idle else {}
        if self._usage is not None and spent:
            entries = [{**entry, "message_index": None} for entry in spent]
            fields["usage"] = [*self._usage, *entries]
        if not fields:
            return
        try:
            await self._save_through_cancellation(**fields)
        except Exception:
            _logger.exception("%r could not save what its unfinished turn spent", self)

    def _snapshot(self) -> ConversationState:
        return ConversationState(tuple(self._messages[1:]), self._bindings)

    def _with_usage(self, turn_usage: Sequence[dict[str, Any]]) -> list[dict[str, Any]] | None:
        """The agent's usage with a turn's appended, indexed as the store counts messages.

        The executor indexes the conversation it was given, which starts with
        the system prompt; stored messages leave it out, so entries point one
        earlier.
        """
        if self._usage is None:
            return None
        stored = [
            {**entry, "message_index": entry["message_index"] - 1}
            if isinstance(entry.get("message_index"), int)
            else dict(entry)
            for entry in turn_usage
        ]
        return [*self._usage, *stored]


@dataclass
class _Start:
    agent_id: str
    parent: Agent | None
    store: Store | None
    rate_limit: ResolvedRateLimit
    config: Config


class _EvaluationSlot(Protocol):
    """A slot that a call's code takes just before it runs and gives back once
    it has run, as the MCP server's evaluation slots are."""

    async def take(self) -> bool:
        """Waits for the slot and returns `True`, or `False` when the call was
        given up first and its code must not run."""
        ...

    def give_back(self) -> None: ...


@dataclass
class _EvalOptions:
    vault: dict[str, Any]
    require_agent: type[Agent] | None
    exclude_tools: Sequence[type[Tool]] | Callable[[Tool], bool]
    slot: _EvaluationSlot | None = None


@dataclass
class _Request:
    kind: str
    payload: Any
    options: Any
    reply: asyncio.Future[Any] | None
    context: contextvars.Context

    def succeed(self, result: Any) -> None:
        if self.reply is not None and not self.reply.done():
            self.reply.set_result(result)

    def fail(self, error: BaseException) -> None:
        if self.reply is not None and not self.reply.done():
            self.reply.set_exception(error)


def _shifted(entry: dict[str, Any], dropped: int) -> dict[str, Any]:
    """A usage entry once the oldest `dropped` stored messages are gone: it points
    as far back, or at no message when its own went with them."""
    index = entry.get("message_index")
    if not isinstance(index, int):
        return entry
    return {**entry, "message_index": index - dropped if index >= dropped else None}


def _in_background(coroutine: Any) -> None:
    task = asyncio.get_running_loop().create_task(coroutine)
    _background.add(task)
    task.add_done_callback(_background.discard)


def resolve_tools(agent_class: type[Agent]) -> tuple[Tool, ...]:
    """The tools an agent class lists, with the classes among them instantiated."""
    return tuple(tool() if isinstance(tool, type) else tool for tool in agent_class.tools)


def current_agent() -> Agent | None:
    """The agent whose turn or evaluation the calling code is part of, if any.

    Inside a tool method this is the agent running the tool.
    """
    return _current.get()


def lookup(agent_id: str) -> Agent | None:
    """The running agent that owns `agent_id` in this process, or `None`.

    An agent recovering an interrupted turn is never handed out: a start
    under its id waits for that turn to finish instead.
    """
    agent = _agents.get(valid_agent_id(agent_id))
    if agent is None or not agent.running or agent._mode == "recover":
        return None
    return agent


def class_name(agent_class: type) -> str:
    """The name an agent class is stored under."""
    return f"{agent_class.__module__}.{agent_class.__qualname__}"


def class_named(name: str) -> type[Agent] | None:
    """The agent class a stored name refers to, among those defined in this process.

    A stored row names a class; it never makes Legion import a module, so the
    module that defines the class must be imported before a conversation of
    it is resumed or recovered.
    """
    return _classes.get(name)


async def start(
    agent_class: type[Agent],
    *,
    agent_id: str | None = None,
    store: Store | None = None,
    rate_limit: RateLimit | None = None,
    vault: Mapping[str, Any] | None = None,
    _mode: StartMode = "normal",
    _owner: Agent | None = None,
    _eval_history: int | None = None,
    _asks_model: bool = False,
    **config: Any,
) -> Agent:
    """Starts a long-lived agent that keeps its conversation across calls.

        agent = await legion.start(AssistantAgent)
        answer = await agent.call("What is the capital of France?")
        follow_up = await agent.call("And its population?")
        await agent.stop()

    The agent runs as a task of the current event loop until `stop`, its
    `idle_timeout`, or the end of the loop; `async with` stops it on the way
    out. Each request it handles sees the context variables and the vault of
    the code that sent it, so a tool acts for whoever called, not for whoever
    started the agent.

    - `store`, `agent_id` - persist the conversation; see `legion.store`. A
      store set with `legion.configure` applies to every agent, and an agent
      started inside another agent's run inherits that agent's. `agent_id`
      needs a store. Without an id one is generated: read `agent.agent_id`.
      An id belongs to one running agent, and a second start raises
      `AlreadyStarted` carrying it, except that a start under the id of a
      conversation recovery is finishing waits for that turn; and to one
      agent class, so starting another class under an id the store holds a
      conversation for raises `AgentClassMismatch`. A start that does not
      finish a turn left running, as `resume` does, closes it, with a note
      telling the model the request was interrupted. With a
      store that claims ids across processes, as `PostgresStore` does, a
      start while another process runs a turn of the conversation raises
      `ClaimedElsewhere` and leaves nothing running and nothing saved.
    - `rate_limit` - a `RateLimit` checked when the agent starts and before
      every turn; see `legion.rate_limiter`. A denied start raises
      `RateLimited` and leaves nothing running and nothing saved.
    - `vault` - values put in the agent's vault for every request, over the
      caller's: the way to hand an agent something when it is started away
      from the code that holds it.
    - any `legion.Config` field, such as `model` or `max_iterations`
    """
    enclosing = current_agent()
    store = store or (enclosing.store if enclosing else None) or configuration.settings.store
    if agent_id is None:
        agent_id = secrets.token_urlsafe(16)
    elif store is None:
        raise ValueError("agent_id requires a store - pass one or set legion.configure(store=...)")
    valid_agent_id(agent_id)

    track_usage = configuration.settings.track_usage
    resolved_limit = rate_limiter.resolve(rate_limit)
    check_store = getattr(resolved_limit.limiter, "check_store", None)
    if resolved_limit.active and check_store is not None:
        check_store(store, track_usage, resolved_limit.rules)
    resolved_config = configuration.resolve(agent_class.config, config)

    owner = _agents.get(agent_id)
    while owner is not None and owner._mode == "recover":
        await owner._stopped.wait()
        owner = _agents.get(agent_id)
    if owner is not None:
        raise AlreadyStarted(owner)
    if _owner is not None:
        limit = _owner.effective_config.max_sub_agents
        running = sum(1 for sub_agent in _owner.sub_agents.values() if sub_agent.running)
        if running >= limit:
            raise ValueError(
                f"this agent already runs {running} sub-agents, as many as it may at once "
                "(max_sub_agents); wait for one to finish, or stop one with stop()"
            )
    if _asks_model:
        # A run that will ask its model fails here on one it cannot reach,
        # before the start saves a row or takes a slot of a rate limit.
        llm.resolve(resolved_config.model)
    agent = agent_class(_Start(agent_id, enclosing, store, resolved_limit, resolved_config))
    agent._mode = _mode
    agent._eval_history = _eval_history
    _agents[agent_id] = agent
    if _owner is not None:
        # Checked and taken with no await between, so concurrent starts
        # cannot all see the same free slot.
        agent._owner = _owner
        _owner.sub_agents[agent_id] = agent

    try:
        await agent._claim()
        stored = await store.get(agent_id) if store is not None else None
        requested = class_name(agent_class)
        if stored is not None and stored.agent_class not in (None, requested):
            raise AgentClassMismatch(agent_id, stored.agent_class, requested)

        # Checked against `max_agents` only, so the agent counts from its start;
        # every turn checks the other limits. Resumed and recovered runs finish
        # work that was already allowed.
        if _mode == "normal":
            await agent._enforce(rate_limiter.start_rules(resolved_limit.rules))

        tools = evaluation.tools_of(agent)
        system_prompt = prompt.system_prompt(agent_class, resolved_config, tools)
        telemetry.emit("legion.agent.started", {"system_time": time.time()}, agent._metadata())
        agent._announced = True

        state = stored.conversation_state if stored is not None else None
        # Only a turn its process never finished is finished now: one stopped
        # on purpose was marked idle.
        running = stored is not None and stored.status == "running"
        finish = _mode != "normal" and running and state is not None and state.unfinished_turn
        if _mode == "recover" and not finish:
            raise NotRecoverable(f"no interrupted turn is stored under {agent_id!r}")
        executor_state = state.executor_state if finish and state is not None else None
        agent._messages = [Message("system", system_prompt), *(state.messages if state else ())]
        agent._usage = list((stored.usage if stored else None) or []) if track_usage else None
        unfinished = state is not None and state.unfinished_turn
        left_behind = not finish and (running or unfinished)
        if unfinished and not finish:
            agent._messages.append(Message("error", _REQUEST_INTERRUPTED))
        if state is not None:
            agent._base_bindings = state.base_bindings
            agent._bindings = state.bindings
            # A turn left behind at a checkpoint keeps what it would have gone
            # back to.
            if not finish and state.executor_state is not None:
                scope = resolved_config.binding_scope
                agent._bindings = {"conversation": state.bindings, "turn": state.base_bindings}.get(
                    scope
                )

        # The conversation started when it was first saved: a start over it
        # later must not count as a new agent towards `max_agents`.
        first_start = stored is None or stored.started_at is None
        await agent._save(
            agent_class=requested,
            parent_agent_id=agent.parent_agent_id,
            started_at=datetime.datetime.now(datetime.UTC) if first_start else None,
            usage=agent._usage,
            # Saved idle, closed and without its checkpoint, so nothing replays
            # it and it holds no running slot.
            **({"status": "idle", "conversation_state": agent._snapshot()} if left_behind else {}),
        )
        # A turn to finish takes the claim over; it is released when that turn ends.
        if not finish:
            await agent._release()
    except BaseException:
        agent._close()
        raise

    agent._vault = dict(vault or {})
    agent._task = asyncio.get_running_loop().create_task(
        agent._serve(finish, executor_state),
        name=f"legion-agent-{agent_id}",
    )
    # A task cancelled before its first step never runs its own cleanup.
    agent._task.add_done_callback(lambda _task: agent._close())
    return agent


def valid_agent_id(agent_id: Any) -> str:
    if isinstance(agent_id, str):
        with contextlib.suppress(UnicodeEncodeError):
            agent_id.encode("utf-8")
            return agent_id
    raise ValueError(f"agent_id must be a valid UTF-8 string, got: {agent_id!r}")
