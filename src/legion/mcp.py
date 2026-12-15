"""Serves an agent to MCP hosts as a server with two tools, `repl` and `help`.

    server = MCPServer(SupportAgent, name="my_app", version="1.0.0")

    app = server.streamable_http_app()      # an ASGI app serving /mcp
    await server.run_stdio()                # or over stdio

An MCP host brings its own model. That model reads the server instructions:
the agent's docstring and its tools, each by name and one-line summary. It
reads a tool in full with `help` before the first call, and the sandbox's
language and rules from the `repl` tool's description. The model then
writes code and the server runs it with `Agent.eval`. The agent makes no
model request of its own, so the application needs no API key; what a
`repl` call costs is one evaluation, plus whatever its tools do. `help` is
answered from the tool docs without touching the agent: nothing saved,
nothing rate limited.

A tool whose `mcp` is `False` is left out over MCP even when the agent lists
it; `AgentTool` and `HumanTool` are two. An agent whose `action_types` allow
no evaluation answers every `repl` call with a tool error.

## Sessions are agents

Every `repl` call runs in a regular agent, started with the options
`legion.start` takes. `session` decides which: it receives a `SessionContext`
for the call and returns those options.

    def session(context: SessionContext) -> dict:
        if context.access_token is None:
            return {}
        user = users.from_subject(context.access_token.subject)
        per_minute = Policy(window_seconds=60, max_evals=30)
        return {
            "agent_id": f"mcp:user:{user.id}",
            "vault": {"current_user": user},
            "rate_limit": RateLimit(rules=[Rule({"user": user.id}, per_minute)]),
        }

With an `agent_id` the call runs in that agent, started on demand and found
again on every later call, whatever MCP session it comes from; it needs a
store. Give each user an id of their own: whoever reaches an agent shares
its history and variables. `vault` is put in the agent for one call and
taken out after it, so it may change from request to request; it is how
tools learn who is calling. Every other option is read once, when the agent
starts. An agent already running under the id keeps its own options, and
must be of the server's agent class or every call to it is refused.

Without an `agent_id`, every MCP session gets an anonymous agent of its own,
started on its first call and stopped when the session is deleted or after
`idle_timeout` (thirty minutes unless `session` says otherwise). It is kept
in no store unless `session` returns one, so sessions that end leave no rows
behind; token, eval and running-agent limits count what a store holds, so
they need one. Over HTTP, pair anonymous agents with a `token_verifier`, or
anyone who reaches the endpoint gets a sandbox.

Over HTTP, sessions need a protocol revision that has them, so the server
does not offer the stateless 2026-07-28 revision there: clients negotiate
the handshake revisions instead. A client that speaks it anyway gets an agent
per call unless `session` names one. `SessionContext.session_id` is the
session the MCP SDK matched the request to, never a header it did not check,
so a caller cannot reach another session's agent by sending its id. Over
stdio there is one caller and one agent, whatever the revision.

## Limits

- A `repl` call is given up on after `request_timeout` seconds: the agent's
  `sandbox_timeout` plus thirty by default, so a slow evaluation fails as a
  sandbox timeout the model can read. A call still waiting for a busy agent
  when it times out never runs; one already running finishes and is saved,
  so a retry runs the code a second time.
- A session's agent keeps the last 40 messages of its conversation, and
  1 MB of variables unless `max_bindings_bytes` is set for it, in the
  agent's `config`, with `legion.configure` or by `session`: the host's
  model keeps its own history. Over HTTP, at most `max_sessions` sessions,
  100 by default, are open at once; see `MCPServer.streamable_http_app`.
- At most `max_concurrent_evaluations` calls, eight by default, evaluate at
  once across every session; each holds a worker process with up to the
  agent's `sandbox_max_memory`. A call takes its slot when its code starts,
  not while it waits for a busy agent, and keeps it until the code ends,
  even past `request_timeout`. The rest wait their turn, and the wait
  counts towards `request_timeout`; a call that times out before its code
  started is told the code did not run.
- One principal evaluates at most `max_evaluations_per_principal` calls at
  once, half the slots and at least one by default, so one caller cannot
  hold every slot while others wait out their timeout; its calls past that
  wait for one of its own to end. The principal is the caller the
  `token_verifier` vouched for: the token's client id, issuer (its `iss`
  claim) and subject together, as the MCP SDK's `principal_components`
  reads them, so one user through two clients counts as two. A verifier
  that leaves `subject` unset makes every user of one client a single
  principal, so set it. Without a token, as over stdio or HTTP without a
  `token_verifier`, there is no principal and no cap of this kind.
- Hosts read only so much of the instructions and of a tool description;
  Claude Code cuts both at 2,048 characters. The server logs a warning when
  either is longer than `instructions_budget`.
- Over HTTP, a request whose `Origin` is not local and not in
  `allowed_origins` is refused with 403, so a web page open in a browser
  cannot reach a server on localhost through DNS rebinding. Requests with
  no `Origin`, as CLI and desktop hosts send them, are served.

Needs the `mcp` extra: `pip install "swmansion-legion[mcp]"`.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import re
from collections.abc import Awaitable, Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

import mcp.types as types
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, principal_components
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.exceptions import MCPError
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import agent as agents
from . import config as configuration
from . import prompt, telemetry
from .agent import Agent
from .errors import (
    AgentClassMismatch,
    AlreadyStarted,
    ClaimedElsewhere,
    EvalError,
    NotRunning,
    RateLimited,
)
from .tool import Tool
from .tools.help import HELP

_logger = logging.getLogger("legion")

DEFAULT_INSTRUCTIONS_BUDGET = 2048
DEFAULT_IDLE_TIMEOUT = 30 * 60.0
DEFAULT_MAX_CONCURRENT_EVALUATIONS = 8
DEFAULT_MAX_SESSIONS = 100
REQUEST_SLACK = 30.0
# The host's model keeps its own history and writes every step, so a session's
# agent keeps less than a chat agent does, unless its settings say otherwise.
EVAL_HISTORY = 40
MAX_BINDINGS_BYTES = 1_000_000

_SESSION_HEADER = "mcp-session-id"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_STDIO_SESSION = "stdio"


@dataclass(frozen=True)
class SessionContext:
    """What is known about the caller of one MCP request.

    `session_id` is the session the MCP SDK matched the request to, `None`
    where there is none. `headers` are the HTTP request's, empty over stdio. `access_token` is
    what the server's `token_verifier` made of the bearer token, `None`
    without one.
    """

    session_id: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    access_token: AccessToken | None = None


Session = Callable[[SessionContext], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]


class MCPServer:
    """An MCP server for one agent class. See the module documentation.

    - `agent` - the `Agent` class to expose
    - `name`, `version` - the server info shown by hosts
    - `session` - picks each call's agent; see "Sessions are agents"
    - `instructions` - text that replaces the generated server instructions
    - `instructions_budget` - how many characters of the instructions and of
      the `repl` description the hosts you target read; `None` skips the check
    - `request_timeout` - seconds one `repl` call may take. Required when the
      agent has no `sandbox_timeout` to derive it from
    - `max_concurrent_evaluations` - `repl` calls that may evaluate at once
    - `max_evaluations_per_principal` - how many of those one principal may
      hold; half of them, and at least one, unless given. See "Limits"
    """

    def __init__(
        self,
        agent: type[Agent],
        *,
        name: str,
        version: str,
        session: Session | None = None,
        instructions: str | None = None,
        instructions_budget: int | None = DEFAULT_INSTRUCTIONS_BUDGET,
        request_timeout: float | None = None,
        max_concurrent_evaluations: int = DEFAULT_MAX_CONCURRENT_EVALUATIONS,
        max_evaluations_per_principal: int | None = None,
    ) -> None:
        if not _positive(max_concurrent_evaluations):
            raise ValueError(
                "expected max_concurrent_evaluations to be a positive integer, "
                f"got: {max_concurrent_evaluations!r}"
            )
        if max_evaluations_per_principal is None:
            max_evaluations_per_principal = max(1, max_concurrent_evaluations // 2)
        elif not _positive(max_evaluations_per_principal):
            raise ValueError(
                "expected max_evaluations_per_principal to be a positive integer, "
                f"got: {max_evaluations_per_principal!r}"
            )
        self.agent = agent
        self.name = name
        self.version = version
        self._session = session
        self._config = configuration.resolve(agent.config, {})
        self._tools: tuple[Tool, ...] = (
            *(tool for tool in agents.resolve_tools(agent) if tool.mcp),
            HELP,
        )
        self._anonymous: dict[str, Agent] = {}
        self._starting: dict[str, asyncio.Future[Agent]] = {}
        self._slots = _EvaluationSlots(max_concurrent_evaluations, max_evaluations_per_principal)
        self._warned_open = False

        if request_timeout is None:
            if self._config.sandbox_timeout is None:
                raise ValueError(
                    f"{agent.__name__} has no sandbox timeout, so no request timeout can be "
                    "derived from it; pass request_timeout to MCPServer"
                )
            request_timeout = self._config.sandbox_timeout + REQUEST_SLACK
        self.request_timeout = request_timeout

        self.instructions = instructions or prompt.system_prompt(
            agent, self._config, self._tools, mode="mcp"
        )
        self.repl_description = _repl_description(self._config)
        if instructions_budget is not None:
            self._check_size("server instructions are", self.instructions, instructions_budget)
            self._check_size("repl tool description is", self.repl_description, instructions_budget)

    def protocol_server(self, *, sessions: bool = False) -> Server[Any]:
        """The MCP SDK server behind this one, for a transport of your own.

        `sessions=True` is for transports whose requests carry a session id,
        as Streamable HTTP's do: a host's variables hang on the session, and
        the stateless protocol revision has none, so that server leaves
        discovery out and clients fall back to the handshake revisions.
        """
        server: Server[Any] = Server(
            self.name,
            version=self.version,
            instructions=self.instructions,
            on_list_tools=self._list_tools,
            on_call_tool=self._call_tool,
        )
        if sessions:
            server.add_request_handler("server/discover", types.RequestParams, _no_discovery)
        return server

    def streamable_http_app(
        self,
        *,
        path: str = "/mcp",
        allowed_origins: Sequence[str] | Literal["any"] = (),
        **options: Any,
    ) -> Starlette:
        """An ASGI application that serves the agent over Streamable HTTP at `path`.

        `allowed_origins` lists the origins, scheme and port included, that
        browsers may call from besides localhost; `"any"` turns the check
        off. Other keyword arguments go to the MCP SDK's
        `Server.streamable_http_app`: `token_verifier` and `auth` for bearer
        tokens, `json_response`, `session_idle_timeout`, `max_sessions`,
        `max_request_body_size` and the rest.

        Run it with any ASGI server. When mounting it inside another
        application, run its lifespan too: the MCP session manager lives in it.

        `max_sessions` defaults to 100 here, not to the SDK's 10,000, since
        every session may hold an agent: up to about 40 x
        `max_message_length` + `max_bindings_bytes` of memory, some 2.6 MB
        with the defaults, so 100 sessions take some 260 MB. A request that
        would open one more is answered 503 until one ends or expires.
        """
        if options.get("token_verifier") is None and not self._warned_open:
            self._warned_open = True
            _logger.warning(
                "%s serves MCP over HTTP without a token_verifier, so anyone who reaches it "
                "can call `repl`; pass token_verifier and auth to streamable_http_app "
                "before exposing it beyond localhost",
                self.name,
            )
        # The Origin check below replaces the SDK's, which also pins the Host
        # header to localhost and so refuses any deployed hostname.
        options.setdefault(
            "transport_security", TransportSecuritySettings(enable_dns_rebinding_protection=False)
        )
        options.setdefault("max_sessions", DEFAULT_MAX_SESSIONS)
        server = self.protocol_server(sessions=True)
        app = server.streamable_http_app(streamable_http_path=path, **options)
        app.add_middleware(_SessionEnd, server=self)
        app.add_middleware(_OriginCheck, allowed_origins=allowed_origins)
        return app

    async def run_stdio(self) -> None:
        """Serves the agent over the process's stdin and stdout until stdin closes.

        stdout carries the protocol, so keep logs off it.
        """
        try:
            async with stdio_server() as (read_stream, write_stream):
                server = self.protocol_server()
                await server.run(read_stream, write_stream, server.create_initialization_options())
        finally:
            await self.end_session(None)

    async def repl(self, code: str, context: SessionContext | None = None) -> str:
        """Runs `code` as one step of the caller's agent and returns the result text.

        What the `repl` tool does, callable without a transport. Raises
        `EvalError` with the text the host's model should read when the code
        failed, was refused, timed out or was rate limited.
        """
        context = context or SessionContext()
        metadata = {"agent": self.agent, "session_id": context.session_id, "code": code}
        options = dict(await self._session_options(context))
        vault = dict(options.pop("vault", None) or {})
        agent, ephemeral = await self._agent_for(context, options)
        metadata["agent_id"] = agent.agent_id

        failure: EvalError | None = None
        text = ""
        slot = _Slot(self._slots, _principal(context.access_token))
        with telemetry.span("legion.mcp.call", metadata) as stop:
            try:
                async with asyncio.timeout(self.request_timeout):
                    text = await agent.eval(
                        code,
                        vault=vault,
                        require_agent=self.agent,
                        exclude_tools=lambda tool: not tool.mcp,
                        _slot=slot,
                    )
            except EvalError as error:
                failure = error
            except TimeoutError:
                timed_out = f"The call timed out after {self.request_timeout * 1000:g} ms"
                if slot.give_up():
                    failure = EvalError(
                        f"{timed_out}. It may still finish and its step be saved, so check "
                        "the variables before running it again."
                    )
                else:
                    failure = EvalError(
                        f"{timed_out} while it waited for its turn, and its code did not "
                        "run; send it again."
                    )
            except RateLimited as error:
                failure = EvalError(_rate_limited(error))
            except NotRunning:
                failure = EvalError("The session's agent stopped; send the call again.")
            finally:
                slot.give_up()
                if ephemeral:
                    agent.cancel()
            stop["success"] = failure is None
            if failure is not None:
                stop["error"] = str(failure)

        if failure is not None:
            raise failure
        return text

    async def help(self, tool: str | None = None, context: SessionContext | None = None) -> str:
        """The reference of one of the agent's tools, or the list of them all.

        What the `help` tool does: the text `Help.help` returns inside `repl`.
        """
        context = context or SessionContext()
        options = await self._session_options(context)
        agent_id = options.get("agent_id")
        anonymous = self.anonymous_agent(context.session_id)
        if agent_id is None and anonymous is not None:
            agent_id = anonymous.agent_id
        metadata = {
            "agent": self.agent,
            "agent_id": agent_id,
            "session_id": context.session_id,
            "tool": tool,
        }
        with telemetry.span("legion.mcp.call", metadata) as stop:
            stop["success"] = True
            if tool is None:
                return prompt.tool_index(self._tools)
            return prompt.tool_help(self._tools, tool)

    async def end_session(self, session_id: str | None) -> None:
        """Stops the anonymous agent of an MCP session that ended."""
        agent = self._anonymous.pop(session_id or _STDIO_SESSION, None)
        if agent is not None:
            agent.cancel()

    def anonymous_agent(self, session_id: str | None) -> Agent | None:
        """The running anonymous agent of an MCP session, if it has one."""
        agent = self._anonymous.get(session_id or _STDIO_SESSION)
        return agent if agent is not None and agent.running else None

    async def _session_options(self, context: SessionContext) -> Mapping[str, Any]:
        if self._session is None:
            return {}
        options = self._session(context)
        if inspect.isawaitable(options):
            options = await options
        return options

    async def _agent_for(
        self, context: SessionContext, options: dict[str, Any]
    ) -> tuple[Agent, bool]:
        """The agent a call runs in, and whether it lives for that call only."""
        options.setdefault("idle_timeout", DEFAULT_IDLE_TIMEOUT)
        configured = {**configuration.settings.config, **self.agent.config}
        if "max_bindings_bytes" not in configured:
            options.setdefault("max_bindings_bytes", MAX_BINDINGS_BYTES)
        agent_id = options.get("agent_id")
        # A request over HTTP that names no session has no later request to
        # share variables with, and must not share them with other callers.
        ephemeral = agent_id is None and context.session_id is None and bool(context.headers)
        if agent_id is None:
            options.setdefault("store", _UNSAVED)

        try:
            if agent_id is not None:
                running = agents.lookup(agent_id)
                return running or await self._start(options), False
            if ephemeral:
                return await self._start(options), True
            return await self._anonymous_for(context.session_id or _STDIO_SESSION, options), False
        except AlreadyStarted as error:
            return error.agent, False
        except AgentClassMismatch as error:
            raise EvalError(
                f"This session's agent id holds a conversation of {error.stored}, "
                f"not {agents.class_name(self.agent)}"
            ) from None
        except RateLimited as error:
            raise EvalError(_rate_limited(error)) from None
        except ClaimedElsewhere:
            raise EvalError(
                "Another process is running a turn of this session's conversation, so its agent "
                "could not start here; send the call again once that turn is over."
            ) from None

    async def _anonymous_for(self, key: str, options: dict[str, Any]) -> Agent:
        """The session's anonymous agent, started once however many calls arrive first."""
        running = self._anonymous.get(key)
        if running is not None and running.running:
            return running
        starting = self._starting.get(key)
        if starting is None:
            starting = self._starting[key] = asyncio.ensure_future(self._start(options))
            starting.add_done_callback(lambda done: self._started(key, done))
        return await asyncio.shield(starting)

    def _started(self, key: str, starting: asyncio.Future[Agent]) -> None:
        del self._starting[key]
        if starting.cancelled() or starting.exception() is not None:
            return
        agent = self._anonymous[key] = starting.result()
        assert agent._task is not None
        agent._task.add_done_callback(lambda _task: self._forget(key, agent))

    def _forget(self, key: str, agent: Agent) -> None:
        if self._anonymous.get(key) is agent:
            del self._anonymous[key]

    async def _start(self, options: Mapping[str, Any]) -> Agent:
        # From an empty context, so the agent holds nothing of the request that
        # happened to start it; every call brings its own.
        return await asyncio.get_running_loop().create_task(
            agents.start(self.agent, **options, _eval_history=EVAL_HISTORY),
            context=contextvars.Context(),
        )

    async def _list_tools(
        self, context: ServerRequestContext[Any, Any], params: Any
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name="repl",
                    description=self.repl_description,
                    input_schema={
                        "type": "object",
                        "properties": {
                            "code": {
                                "type": "string",
                                "description": "Code to execute in the sandbox",
                            }
                        },
                        "required": ["code"],
                    },
                ),
                types.Tool(
                    name="help",
                    description=_HELP_DESCRIPTION,
                    input_schema={
                        "type": "object",
                        "properties": {
                            "tool": {
                                "type": "string",
                                "description": (
                                    "Tool name as listed in the server instructions; "
                                    "omit to list all tools"
                                ),
                            }
                        },
                    },
                ),
            ]
        )

    async def _call_tool(
        self, context: ServerRequestContext[Any, Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        arguments = params.arguments or {}
        session = _session_context(context)
        try:
            if params.name == "repl":
                code = arguments.get("code")
                if not isinstance(code, str):
                    raise EvalError("repl takes the code to run as a string")
                text = await self.repl(code, session)
            elif params.name == "help":
                tool = arguments.get("tool")
                text = await self.help(tool if isinstance(tool, str) else None, session)
            else:
                raise MCPError(code=types.INVALID_PARAMS, message=f"Unknown tool: {params.name}")
        except EvalError as error:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(error))], is_error=True
            )
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    def _check_size(self, what: str, text: str, budget: int) -> None:
        if len(text) <= budget:
            return
        kept, lost = text[:budget], text[budget:]
        last_words = " ".join(kept.split()[-6:])
        headings = re.findall(r"^#+ (.+)$", lost, flags=re.MULTILINE)
        sections = f" That drops the sections: {', '.join(headings)}." if headings else ""
        _logger.warning(
            "%s: %s %d characters, and hosts that cap them at %d (Claude Code does) stop reading "
            'after "...%s".%s Shorten the agent\'s docstring or pass instructions to MCPServer, '
            "or set instructions_budget (an integer, or None to skip this check).",
            self.name,
            what,
            len(text),
            budget,
            last_words,
            sections,
        )


class _OriginCheck:
    """Refuses browser requests from origins that are neither local nor listed."""

    def __init__(self, app: ASGIApp, allowed_origins: Sequence[str] | Literal["any"]) -> None:
        self.app = app
        self.allowed_origins = allowed_origins

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and self.allowed_origins != "any":
            origin = _header(scope, "origin")
            if origin is not None and not self._allowed(origin):
                response = PlainTextResponse(
                    f"Origin {origin} is not allowed; list it in allowed_origins", status_code=403
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)

    def _allowed(self, origin: str) -> bool:
        return urlsplit(origin).hostname in _LOCAL_HOSTS or origin in self.allowed_origins


class _EvaluationSlots:
    """A server's evaluation slots: `total` at once, of which one principal
    holds at most `per_principal`. A call that may not take one now waits, in
    the order the calls came, until it may."""

    def __init__(self, total: int, per_principal: int) -> None:
        self._total = total
        self._per_principal = per_principal
        self._taken = 0
        self._taken_by: dict[Hashable, int] = {}
        self.waiting: list[_Slot] = []

    def free(self, principal: Hashable | None) -> bool:
        if self._taken >= self._total:
            return False
        return principal is None or self._taken_by.get(principal, 0) < self._per_principal

    def grant(self, principal: Hashable | None) -> None:
        self._taken += 1
        if principal is not None:
            self._taken_by[principal] = self._taken_by.get(principal, 0) + 1

    def give_back(self, principal: Hashable | None) -> None:
        self._taken -= 1
        if principal is not None:
            left = self._taken_by.pop(principal) - 1
            if left:
                self._taken_by[principal] = left
        for slot in list(self.waiting):
            # A waiter whose task was cancelled leaves the queue only when the
            # task next runs, which may be after this.
            if slot.granted.done():
                self.waiting.remove(slot)
            elif self.free(slot.principal):
                self.waiting.remove(slot)
                self.grant(slot.principal)
                slot.granted.set_result(True)


class _Slot:
    """One `repl` call's claim on an evaluation slot. The agent takes it just
    before the call's code runs and gives it back once the code has run."""

    def __init__(self, slots: _EvaluationSlots, principal: Hashable | None) -> None:
        self.principal = principal
        self.granted: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._slots = slots
        self._started = False
        self._given_up = False

    async def take(self) -> bool:
        if self._given_up:
            return False
        slots = self._slots
        if slots.free(self.principal):
            slots.grant(self.principal)
        else:
            slots.waiting.append(self)
            try:
                if not await self.granted:
                    return False
            except asyncio.CancelledError:
                if self in slots.waiting:
                    slots.waiting.remove(self)
                elif self.granted.done() and not self.granted.cancelled() and self.granted.result():
                    slots.give_back(self.principal)
                raise
        # Granted while the agent's task had yet to resume, and given up since.
        if self._given_up:
            slots.give_back(self.principal)
            return False
        self._started = True
        return True

    def give_back(self) -> None:
        self._slots.give_back(self.principal)

    def give_up(self) -> bool:
        """Gives up on the call, so its code does not start if it has not, and
        returns whether it had."""
        self._given_up = True
        if not self.granted.done():
            if self in self._slots.waiting:
                self._slots.waiting.remove(self)
            self.granted.set_result(False)
        return self._started


def _principal(token: AccessToken | None) -> Hashable | None:
    return None if token is None else principal_components(token)


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


class _SessionEnd:
    """Stops a session's anonymous agent when the host deletes the session.

    Only once the MCP SDK has accepted the deletion: it checks the session
    and its owner, and a refused request must not end anyone's agent.
    """

    def __init__(self, app: ASGIApp, server: MCPServer) -> None:
        self.app = app
        self.server = server

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "DELETE":
            await self.app(scope, receive, send)
            return

        status = 0

        async def watched(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        await self.app(scope, receive, watched)
        session_id = _header(scope, _SESSION_HEADER)
        if 200 <= status < 300 and session_id is not None:
            await self.server.end_session(session_id)


class _Unsaved:
    """The store of an anonymous agent whose session names none: it keeps nothing."""

    persistence_frequency = "turn"

    def __repr__(self) -> str:
        return "no store (an anonymous MCP agent keeps none unless session returns one)"

    async def get(self, agent_id: str) -> None:
        return None

    async def list(self, limit: int) -> list[Any]:
        return []

    async def save(self, payload: Any) -> None:
        return None


_UNSAVED = _Unsaved()


def _header(scope: Scope, name: str) -> str | None:
    wanted = name.encode("ascii")
    for key, value in scope["headers"]:
        if key == wanted:
            return value.decode("latin-1")
    return None


def _session_context(context: ServerRequestContext[Any, Any]) -> SessionContext:
    request = context.request
    if request is None:
        return SessionContext()
    headers = {name.lower(): value for name, value in request.headers.items()}
    return SessionContext(
        session_id=_matched_session(context),
        headers=headers,
        access_token=get_access_token(),
    )


def _matched_session(context: ServerRequestContext[Any, Any]) -> str | None:
    # The SDK keeps the session it matched, after checking it exists and
    # belongs to the caller, only on the connection, which it does not
    # expose. The header is no substitute: requests on the 2026-07-28
    # revision and to stateless apps carry one nobody checked. If the
    # attribute ever moves, every call gets an agent of its own, never
    # someone else's.
    connection = getattr(context.session, "_connection", None)
    session_id = getattr(connection, "session_id", None)
    return session_id if isinstance(session_id, str) else None


async def _no_discovery(context: ServerRequestContext[Any, Any], params: Any) -> Any:
    raise MCPError(code=types.METHOD_NOT_FOUND, message="Method not found", data="server/discover")


def _rate_limited(error: RateLimited) -> str:
    return f"Rate limit exceeded ({', '.join(error.violations)}). Try again later."


def _repl_description(config: Any) -> str:
    """What the host reads about `repl`: the language, whether variables survive
    between calls, and the sandbox's rules in full, since the instructions
    under `tool_docs="on_demand"` do not carry them."""
    sandbox = config.sandbox
    if config.binding_scope == "iteration":
        variables = "Variables do not persist between calls."
    else:
        variables = "Variables persist across calls."
    return (
        f"Run {sandbox.language} code in this server's sandbox and see its result. Call the "
        f"tools the server instructions list as `Name.method(...)`. {variables}\n\n"
        f"{sandbox.language} rules:\n{sandbox.constraints.rstrip()}\n"
    )


_HELP_DESCRIPTION = (
    "Full reference for one of this server's tools: its methods, arguments and return shapes. "
    "Call it with `tool` set to a name from the server instructions; with no `tool` it lists "
    "every tool with a one-line summary. Inside `repl`, `Help.help(Name)` and `Help.help()` "
    "return the same text as a string you can search or slice in code; prefer that when you "
    "are already writing code."
)

__all__ = ["MCPServer", "SessionContext"]
