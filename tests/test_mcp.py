"""The MCP server: what it tells a host, how sessions map to agents, and a real round trip."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import socket
import urllib.error
import urllib.request

import httpx2
import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.provider import AccessToken

import legion
from legion import (
    Agent,
    AgentTool,
    EvalError,
    HumanTool,
    Policy,
    RateLimit,
    RateLimitExceeded,
    Rule,
    Tool,
)
from legion.mcp import MCPServer, SessionContext, _EvaluationSlots, _Slot
from legion.sandbox import PythonSandbox
from tests.support import (
    ClaimingStore,
    LocalTool,
    MathAgent,
    MathTool,
    RecordingStore,
    SlowTool,
    VaultAgent,
    wait_until,
)

request_token: contextvars.ContextVar[str] = contextvars.ContextVar("token", default="none")


class TokenTool(Tool):
    """Reports the token of the request it runs for."""

    def token(self):
        return request_token.get()


class TokenAgent(Agent):
    """Agent whose tool reads the request's token."""

    tools = [TokenTool]


class HoldTool(Tool):
    """Holds its evaluation open for a moment and counts how many do at once."""

    running = 0
    most = 0

    async def hold(self):
        HoldTool.running += 1
        HoldTool.most = max(HoldTool.most, HoldTool.running)
        try:
            await asyncio.sleep(0.1)
        finally:
            HoldTool.running -= 1


class HoldAgent(Agent):
    """Agent whose evaluations take a moment."""

    tools = [HoldTool]


class GateTool(Tool):
    """Holds its evaluation open until the test opens the gate, and records who came in."""

    gate = asyncio.Event()
    inside: list[str] = []
    entered: list[str] = []

    @classmethod
    def reset(cls):
        cls.gate = asyncio.Event()
        cls.inside = []
        cls.entered = []

    async def enter(self, who):
        GateTool.entered.append(who)
        GateTool.inside.append(who)
        try:
            await GateTool.gate.wait()
        finally:
            GateTool.inside.remove(who)


class GateAgent(Agent):
    """Agent whose evaluations wait at a gate."""

    tools = [GateTool]


class SlowStore(RecordingStore):
    """A store that takes a moment to answer, as one over a network does."""

    async def get(self, agent_id):
        await asyncio.sleep(0.01)
        return await super().get(agent_id)


class ConfiguredAgent(Agent):
    """Agent with a short sandbox timeout and per-call variables."""

    tools = [MathTool]
    config = {"sandbox_timeout": 1, "binding_scope": "iteration"}


class EndlessAgent(Agent):
    """Agent whose evals never time out."""

    config = {"sandbox_timeout": None}


class CustomPromptAgent(Agent):
    """Agent with a hand-written prompt."""

    system_prompt = "Do exactly as I say."


class SlowAgent(Agent):
    """Agent whose tool can outlast the transport."""

    tools = [SlowTool]


class DelegatingAgent(Agent):
    """Agent that delegates work and asks humans."""

    tools = [AgentTool(), HumanTool(), LocalTool, MathTool]


class FullDocsAgent(Agent):
    """Agent that wants its tools embedded in full."""

    tools = [MathTool]
    config = {"tool_docs": "inline"}


class ReadOnlyAgent(Agent):
    """Agent that answers without running code."""

    action_types = ("return", "done")


VerboseAgent = type(
    "VerboseAgent",
    (Agent,),
    {
        "__doc__": "An agent whose purpose statement runs long. "
        + "It does math, and it says so at length. " * 60,
        "tools": [MathTool],
    },
)


class DenyingLimiter:
    """Denies every call whose rule names the user `denied`."""

    async def enforce(self, agent_id, rules):
        [rule] = rules
        if rule.identity["user"] == "denied":
            raise RateLimitExceeded(
                agent_id=agent_id,
                identity=rule.identity,
                policy=rule.policy,
                usage={"evals": 30},
                violations=["max_evals"],
            )


def session(session_id="session-1", **headers):
    return SessionContext(session_id=session_id, headers={"host": "test", **headers})


def token_session(session_id, subject):
    token = AccessToken(token=f"token-{session_id}", client_id="host", scopes=[], subject=subject)
    return SessionContext(session_id=session_id, headers={"host": "test"}, access_token=token)


def math_server(**options):
    return MCPServer(MathAgent, name="math", version="1.2.3", **options)


def user_server(store, agent=VaultAgent):
    def pick(context):
        user = context.headers["x-user"]
        token = context.headers.get("x-token")
        rule = Rule({"user": user}, Policy(window_seconds=1, max_evals=30))
        return {
            "store": store,
            "agent_id": f"mcp:user:{user}",
            "vault": {"current_user": user, "token": token},
            "rate_limit": RateLimit(limiter=DenyingLimiter(), rules=[rule]),
        }

    return MCPServer(agent, name="users", version="0.1.0", session=pick)


class TestWhatTheHostReads:
    def test_the_instructions_describe_the_agent_its_tools_and_the_two_mcp_tools(self):
        instructions = math_server().instructions
        assert "An agent that does math." in instructions
        assert "- `MathTool` - This is math tool docstring." in instructions
        assert "Python" in instructions and "`repl`" in instructions and "`help`" in instructions
        assert "performs math operations" not in instructions

    def test_inline_tool_docs_embed_the_tools(self):
        instructions = MCPServer(FullDocsAgent, name="full", version="1").instructions
        assert "### MathTool" in instructions and "performs math operations" in instructions

    def test_the_instructions_say_how_long_variables_live(self):
        assert "Variables persist" in math_server().instructions
        configured = MCPServer(ConfiguredAgent, name="configured", version="1")
        assert "Variables do not persist" in configured.instructions

    def test_an_agents_own_system_prompt_is_not_used(self):
        instructions = MCPServer(CustomPromptAgent, name="custom", version="1").instructions
        assert "Agent with a hand-written prompt." in instructions
        assert "Do exactly as I say." not in instructions

    def test_instructions_can_be_replaced(self):
        assert math_server(instructions="Short and sweet.").instructions == "Short and sweet."

    def test_the_repl_description_carries_the_language_and_its_rules(self):
        description = math_server().repl_description
        assert description.startswith("Run Python code in this server's sandbox")
        assert PythonSandbox.constraints in description
        assert "Variables persist across calls." in description
        configured = MCPServer(ConfiguredAgent, name="configured", version="1")
        assert "Variables do not persist between calls." in configured.repl_description

    def test_the_default_texts_fit_what_claude_code_reads(self, caplog):
        with caplog.at_level(logging.WARNING, logger="legion"):
            server = math_server()
        assert caplog.text == ""
        assert len(server.instructions) < 2048 and len(server.repl_description) < 2048

    def test_oversize_instructions_draw_a_warning_naming_what_is_lost(self, caplog):
        with caplog.at_level(logging.WARNING, logger="legion"):
            MCPServer(VerboseAgent, name="verbose", version="1")
        assert "verbose: server instructions are" in caplog.text
        assert "cap them at 2048" in caplog.text and "stop reading after" in caplog.text
        assert "drops the sections: Available Tools" in caplog.text

    def test_a_roomy_or_absent_budget_is_quiet(self, caplog):
        with caplog.at_level(logging.WARNING, logger="legion"):
            MCPServer(VerboseAgent, name="roomy", version="1", instructions_budget=100_000)
            MCPServer(VerboseAgent, name="unchecked", version="1", instructions_budget=None)
        assert caplog.text == ""

    def test_the_request_timeout_is_the_sandbox_timeout_plus_thirty_seconds(self):
        assert MCPServer(ConfiguredAgent, name="c", version="1").request_timeout == 31
        assert (
            MCPServer(ConfiguredAgent, name="c", version="1", request_timeout=10).request_timeout
            == 10
        )
        with pytest.raises(ValueError, match="pass request_timeout to MCPServer"):
            MCPServer(EndlessAgent, name="endless", version="1")
        assert (
            MCPServer(EndlessAgent, name="endless", version="1", request_timeout=5).request_timeout
            == 5
        )


class TestHelp:
    async def test_lists_every_tool_or_describes_one(self):
        server = math_server()
        listing = await server.help()
        assert "- `MathTool` - This is math tool docstring." in listing and "- `Help` -" in listing
        reference = await server.help("MathTool")
        assert "### MathTool" in reference and "performs math operations" in reference

    async def test_an_unknown_name_returns_the_list_and_starts_no_agent(self):
        server = math_server()
        text = await server.help('x") import os', session())
        assert "No tool named" in text and "- `MathTool` -" in text
        assert server.anonymous_agent("session-1") is None

    async def test_is_no_evaluation_so_a_rate_limited_session_still_reads_it(self):
        server = user_server(RecordingStore())
        assert "- `Help` -" in await server.help(None, session(**{"x-user": "denied"}))

    async def test_is_a_span_naming_the_tool_and_the_agent_once_there_is_one(self, events):
        server = math_server()
        await server.help("MathTool", session("session-9"))
        start = next(metadata for name, _, metadata in events if name == "legion.mcp.call.start")
        assert start["agent"] is MathAgent and start["agent_id"] is None
        assert (start["session_id"], start["tool"]) == ("session-9", "MathTool")
        stop = next(metadata for name, _, metadata in events if name == "legion.mcp.call.stop")
        assert stop["success"] is True

        events.clear()
        named = user_server(RecordingStore())
        await named.help(None, session(**{"x-user": "alice"}))
        start = next(metadata for name, _, metadata in events if name == "legion.mcp.call.start")
        assert (start["agent_id"], start["tool"]) == ("mcp:user:alice", None)


class TestToolsLeftOut:
    async def test_tools_that_opt_out_of_mcp_are_not_listed_or_callable(self):
        server = MCPServer(DelegatingAgent, name="delegating", version="1")
        for name in ("AgentTool", "HumanTool", "LocalTool"):
            assert name not in server.instructions
            assert "No tool named" in await server.help(name)
        assert "MathTool" in server.instructions
        listing = await server.help()
        assert "AgentTool" not in listing and "LocalTool" not in listing

        with pytest.raises(EvalError, match="NameError"):
            await server.repl("AgentTool.call", session())
        with pytest.raises(EvalError, match="NameError"):
            await server.repl("LocalTool.ping()", session())
        assert "983" in await server.repl("MathTool.random_add(1, 0)", session())
        assert "`AgentTool`" not in await server.repl("Help.help()", session())

    async def test_an_agent_started_elsewhere_serves_mcp_calls_without_them_and_keeps_them(self):
        store = RecordingStore()
        agent = await legion.start(DelegatingAgent, store=store, agent_id="mcp:user:preset")
        server = MCPServer(
            DelegatingAgent,
            name="preset",
            version="1",
            session=lambda context: {"store": store, "agent_id": "mcp:user:preset"},
        )
        with pytest.raises(EvalError, match="NameError"):
            await server.repl("LocalTool.ping()", session())
        assert "'pong'" in await agent.eval("LocalTool.ping()")

    async def test_an_agent_that_runs_no_code_answers_with_an_error(self):
        server = MCPServer(ReadOnlyAgent, name="read-only", version="1")
        with pytest.raises(EvalError, match="ReadOnlyAgent runs no code"):
            await server.repl("1", session())


class TestAnonymousSessions:
    async def test_the_first_call_starts_the_agent_and_later_calls_keep_its_variables(self):
        server = math_server()
        await server.repl("x = MathTool.random_add(1, 0)", session())
        text = await server.repl("x + 1", session())
        assert "984" in text and "Available variables: `x`" in text
        assert server.anonymous_agent("session-1").running

    async def test_sessions_do_not_share_variables(self):
        server = math_server()
        await server.repl("x = 1", session("first"))
        with pytest.raises(EvalError, match="NameError: name 'x' is not defined"):
            await server.repl("x", session("second"))

    async def test_the_agent_stops_with_the_session(self):
        server = math_server()
        await server.repl("1", session())
        agent = server.anonymous_agent("session-1")
        await server.end_session("session-1")
        await asyncio.wait_for(agent.wait(), 1)
        assert server.anonymous_agent("session-1") is None

    async def test_the_agent_stops_when_nobody_calls_for_its_idle_timeout(self):
        server = math_server(session=lambda context: {"idle_timeout": 0.05})
        await server.repl("x = 1", session())
        agent = server.anonymous_agent("session-1")
        await asyncio.wait_for(agent.wait(), 1)
        with pytest.raises(EvalError, match="NameError"):
            await server.repl("x", session())

    async def test_tools_see_the_context_of_each_call_not_of_the_first(self):
        server = MCPServer(TokenAgent, name="tokens", version="1")
        request_token.set("admin")
        assert "'admin'" in await server.repl("TokenTool.token()", session())
        request_token.set("read-only")
        assert "'read-only'" in await server.repl("TokenTool.token()", session())

    async def test_a_stopped_agent_is_forgotten_with_its_session(self):
        server = math_server(session=lambda context: {"idle_timeout": 0.05})
        await server.repl("1", session())
        await asyncio.wait_for(server.anonymous_agent("session-1").wait(), 1)
        await asyncio.sleep(0)
        assert server._anonymous == {}

    async def test_concurrent_first_calls_of_a_session_share_one_agent(self):
        server = math_server(session=lambda context: {"store": SlowStore()})
        await asyncio.gather(*(server.repl(f"x{index} = {index}", session()) for index in range(3)))
        assert "```\n3\n```" in await server.repl("x0 + x1 + x2", session())
        assert len(legion.agent._agents) == 1

    async def test_anonymous_agents_are_saved_only_to_a_store_session_names(self):
        configured = RecordingStore()
        legion.configure(store=configured)
        await math_server().repl("x = 1", session("first"))
        assert configured.writes == []
        named = RecordingStore()
        await math_server(session=lambda context: {"store": named}).repl("x = 1", session("second"))
        assert named.writes and configured.writes == []

    async def test_usage_limits_on_an_anonymous_agent_need_the_limiters_store(self):
        limiter = legion.InMemoryRateLimiter()
        rule = Rule({"ip": "203.0.113.42"}, Policy(window_seconds=60, max_evals=1))

        def pick(context, store=None):
            options = {"rate_limit": RateLimit(limiter=limiter, rules=[rule])}
            return {**options, "store": store} if store else options

        with pytest.raises(ValueError, match="need the agent's store to be the limiter's"):
            await math_server(session=pick).repl("1", session("first"))
        limited = math_server(session=lambda context: pick(context, limiter.store))
        await limited.repl("1", session("second"))
        with pytest.raises(EvalError, match=r"Rate limit exceeded \(max_evals\)"):
            await limited.repl("2", session("second"))

    async def test_evaluations_past_the_cap_wait_for_a_free_slot(self):
        HoldTool.running = HoldTool.most = 0
        server = MCPServer(HoldAgent, name="hold", version="1", max_concurrent_evaluations=2)
        await asyncio.gather(
            *(
                server.repl("await HoldTool.hold()", session(f"session-{index}"))
                for index in range(5)
            )
        )
        assert HoldTool.most == 2

    async def test_a_call_that_times_out_keeps_its_slot_until_its_code_ends(self):
        GateTool.reset()
        server = MCPServer(
            GateAgent, name="gate", version="1", max_concurrent_evaluations=1, request_timeout=0.5
        )
        with pytest.raises(EvalError, match="It may still finish"):
            await server.repl("await GateTool.enter('first')", session("first"))
        with pytest.raises(EvalError, match="its code did not run; send it again"):
            await server.repl("await GateTool.enter('second')", session("second"))
        assert GateTool.inside == ["first"]
        GateTool.gate.set()
        await wait_until(lambda: GateTool.inside == [])
        assert "```\n2\n```" in await server.repl("1 + 1", session("third"))
        assert GateTool.entered == ["first"]

    async def test_one_principal_holds_at_most_half_the_slots(self):
        GateTool.reset()
        server = MCPServer(GateAgent, name="gate", version="1", max_concurrent_evaluations=4)
        callers = [("alice", 0), ("alice", 1), ("alice", 2), ("bob", 0), ("bob", 1)]
        calls = [
            asyncio.create_task(
                server.repl(f"await GateTool.enter('{who}')", token_session(f"{who}-{index}", who))
            )
            for who, index in callers
        ]
        await wait_until(lambda: len(GateTool.inside) == 4)
        await asyncio.sleep(0.05)
        assert sorted(GateTool.inside) == ["alice", "alice", "bob", "bob"]
        GateTool.gate.set()
        await asyncio.gather(*calls)
        assert sorted(GateTool.entered) == ["alice"] * 3 + ["bob"] * 2

    async def test_calls_without_a_principal_may_take_every_slot(self):
        GateTool.reset()
        server = MCPServer(
            GateAgent,
            name="gate",
            version="1",
            max_concurrent_evaluations=3,
            max_evaluations_per_principal=1,
        )
        calls = [
            asyncio.create_task(server.repl("await GateTool.enter('nobody')", session(f"s{index}")))
            for index in range(3)
        ]
        await wait_until(lambda: len(GateTool.inside) == 3)
        GateTool.gate.set()
        await asyncio.gather(*calls)

    async def test_a_principal_over_its_cap_waits_for_its_own_slot(self):
        GateTool.reset()
        server = MCPServer(
            GateAgent,
            name="gate",
            version="1",
            max_concurrent_evaluations=3,
            max_evaluations_per_principal=1,
            request_timeout=1,
        )
        first = asyncio.create_task(
            server.repl("await GateTool.enter('alice')", token_session("alice-0", "alice"))
        )
        await wait_until(lambda: GateTool.inside == ["alice"])
        with pytest.raises(EvalError, match="its code did not run"):
            await server.repl("await GateTool.enter('alice')", token_session("alice-1", "alice"))
        assert "```\n2\n```" in await server.repl("1 + 1", token_session("bob-0", "bob"))
        with pytest.raises(EvalError, match="It may still finish"):
            await first
        GateTool.gate.set()
        await wait_until(lambda: GateTool.inside == [])
        assert GateTool.entered == ["alice"]

    def test_the_per_principal_cap_is_a_positive_integer(self):
        for value in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="max_evaluations_per_principal"):
                MCPServer(MathAgent, name="m", version="1", max_evaluations_per_principal=value)

    async def test_a_single_slot_still_serves_a_principal(self):
        server = math_server(max_concurrent_evaluations=1)
        assert "```\n2\n```" in await server.repl("1 + 1", token_session("s", "alice"))

    async def test_anonymous_agents_default_to_a_thirty_minute_idle_timeout(self):
        server = math_server()
        await server.repl("1", session())
        assert server.anonymous_agent("session-1").effective_config.idle_timeout == 1800

    async def test_a_request_over_http_without_a_session_gets_an_agent_for_that_call_only(self):
        server = math_server()
        sessionless = SessionContext(session_id=None, headers={"host": "test"})
        await server.repl("x = 1", sessionless)
        with pytest.raises(EvalError, match="NameError"):
            await server.repl("x", sessionless)
        await asyncio.sleep(0.05)
        assert legion.agent._agents == {}

    async def test_stdio_has_one_caller_and_one_agent(self):
        server = math_server()
        await server.repl("x = 1")
        assert "```\n1\n```" in await server.repl("x")
        await server.end_session(None)
        await asyncio.sleep(0.05)
        assert legion.agent._agents == {}

    async def test_every_call_is_a_span_naming_the_session_and_the_agent(self, events):
        server = math_server()
        await server.repl("1", session("session-7"))
        with pytest.raises(EvalError) as raised:
            await server.repl("1 +", session("session-7"))
        agent_id = server.anonymous_agent("session-7").agent_id
        spans = [
            (name, metadata) for name, _, metadata in events if name.startswith("legion.mcp.call")
        ]
        assert [name.rsplit(".", 1)[-1] for name, _ in spans] == ["start", "stop", "start", "stop"]
        first_start, first_stop, _, second_stop = (metadata for _, metadata in spans)
        assert first_start["agent"] is MathAgent and first_start["agent_id"] == agent_id
        assert (first_start["session_id"], first_start["code"]) == ("session-7", "1")
        assert first_stop["success"] is True
        assert second_stop["success"] is False and second_stop["error"] == str(raised.value)

    async def test_a_cancelled_call_leaves_the_agent_so_the_next_call_queues_behind_it(self):
        server = MCPServer(SlowAgent, name="slow", version="1")
        cancelled = asyncio.create_task(server.repl("await SlowTool.wait(0.2)\nx = 1", session()))
        await wait_until(lambda: server.anonymous_agent("session-1") is not None)
        agent = server.anonymous_agent("session-1")
        await asyncio.sleep(0.05)
        cancelled.cancel()
        assert "```\n1\n```" in await server.repl("x", session())
        assert server.anonymous_agent("session-1") is agent

    async def test_a_session_whose_agent_may_not_start_gets_an_error_and_no_agent(self):
        rule = Rule({"user": "denied"}, Policy(window_seconds=1, max_agents=1))
        server = math_server(
            session=lambda context: {
                "rate_limit": RateLimit(limiter=DenyingLimiter(), rules=[rule])
            }
        )
        with pytest.raises(
            EvalError, match=r"Rate limit exceeded \(max_evals\)\. Try again later\."
        ):
            await server.repl("1", session())
        assert server.anonymous_agent("session-1") is None and legion.agent._agents == {}


class TestEvaluationSlots:
    async def test_a_waiter_cancelled_as_a_slot_frees_leaves_it_to_the_next(self):
        slots = _EvaluationSlots(1, 1)
        holder = _Slot(slots, ("host", None, "alice"))
        assert await holder.take()
        waiter = _Slot(slots, ("host", None, "bob"))
        waiting = asyncio.create_task(waiter.take())
        await asyncio.sleep(0)
        # In one pass, before the waiter's task runs again: its agent is
        # cancelled as the holder's code ends.
        waiting.cancel()
        holder.give_back()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert await asyncio.wait_for(_Slot(slots, ("host", None, "carol")).take(), 1)


class TestNamedSessions:
    async def test_the_caller_picks_the_agent_whatever_the_session(self):
        server = user_server(RecordingStore())
        await server.repl("x = 40", session("first-host", **{"x-user": "alice"}))
        assert "42" in await server.repl("x + 2", session("second-host", **{"x-user": "alice"}))
        with pytest.raises(EvalError, match="NameError"):
            await server.repl("x", session("third-host", **{"x-user": "bob"}))
        assert legion.lookup("mcp:user:alice") is not legion.lookup("mcp:user:bob")

    async def test_every_call_is_saved_as_a_step_of_the_users_conversation(self):
        store = RecordingStore()
        server = user_server(store)
        carol = session(**{"x-user": "carol"})
        result = await server.repl("1 + 1", carol)
        with pytest.raises(EvalError) as raised:
            await server.repl("1 +", carol)
        payload = await store.get("mcp:user:carol")
        first_action, saved_result, _second, saved_error = payload.conversation_state.messages
        assert json.loads(first_action.content)["code"] == "1 + 1"
        assert (saved_result.type, saved_result.content) == ("eval_result", result)
        assert (saved_error.type, saved_error.content) == ("error", str(raised.value))
        assert [entry["evals"] for entry in payload.usage] == [1, 1]

    async def test_a_rate_limited_call_is_an_error_and_leaves_no_step(self):
        store = RecordingStore()
        server = user_server(store)
        with pytest.raises(EvalError, match=r"Rate limit exceeded \(max_evals\)\."):
            await server.repl("x = 1", session(**{"x-user": "denied"}))
        payload = await store.get("mcp:user:denied")
        assert payload.conversation_state is None and payload.usage == []

    async def test_the_vault_follows_every_call_and_leaves_nothing_behind(self):
        server = user_server(RecordingStore())
        morning = session(**{"x-user": "frank", "x-token": "morning"})
        evening = session(**{"x-user": "frank", "x-token": "evening"})
        without = session(**{"x-user": "frank"})
        assert "morning" in await server.repl("VaultTool.token()", morning)
        assert "evening" in await server.repl("VaultTool.token()", evening)
        text = await server.repl("VaultTool.token()", without)
        assert "morning" not in text and "evening" not in text

    async def test_concurrent_sessions_on_one_agent_serialise_and_keep_every_step(self):
        store = RecordingStore()
        server = user_server(
            store, agent=type("ConversationVaultAgent", (VaultAgent,), {"__doc__": "Shared."})
        )
        contexts = [session(f"host-{index}", **{"x-user": "grace"}) for index in range(4)]
        await server.repl("x = 0", contexts[0])
        await asyncio.gather(*(server.repl("x = x + 1\nx", context) for context in contexts))
        payload = await store.get("mcp:user:grace")
        assert len(payload.conversation_state.messages) == 10
        assert "```\n4\n```" in await server.repl("x", contexts[0])

    async def test_a_call_that_times_out_behind_a_busy_agent_never_runs(self):
        store = RecordingStore()
        server = MCPServer(
            SlowAgent,
            name="shared-slow",
            version="1",
            request_timeout=0.2,
            session=lambda context: {"store": store, "agent_id": "mcp:user:slow"},
        )
        await server.repl("0", session("host-1"))
        slow = asyncio.create_task(
            server.repl("await SlowTool.wait(0.4)\nslow_done = True", session("host-1"))
        )
        await asyncio.sleep(0.05)
        queued = asyncio.create_task(server.repl("ran = True", session("host-2")))
        with pytest.raises(EvalError, match=r"timed out after 200 ms\. It may still finish"):
            await slow
        with pytest.raises(
            EvalError,
            match=r"timed out after 200 ms while it waited for its turn, and its code did not run",
        ):
            await queued
        await asyncio.sleep(0.3)
        text = await server.repl("slow_done, 'ran' in locals()", session("host-1"))
        assert "(True, False)" in text

    async def test_calls_queued_behind_a_busy_agent_hold_no_slot(self):
        GateTool.reset()
        store = RecordingStore()
        server = MCPServer(
            GateAgent,
            name="gate",
            version="1",
            max_concurrent_evaluations=2,
            session=lambda context: {
                "store": store,
                "agent_id": f"mcp:user:{context.headers['x-user']}",
            },
        )
        alice = [session(f"alice-{index}", **{"x-user": "alice"}) for index in range(2)]
        calls = [
            asyncio.create_task(server.repl("await GateTool.enter('alice')", context))
            for context in alice
        ]
        await wait_until(lambda: GateTool.inside == ["alice"])
        bob = session("bob", **{"x-user": "bob"})
        assert "```\n2\n```" in await asyncio.wait_for(server.repl("1 + 1", bob), 5)
        GateTool.gate.set()
        await asyncio.gather(*calls)

    async def test_an_agent_stopped_for_idleness_continues_from_the_store(self):
        store = RecordingStore()
        server = math_server(
            session=lambda context: {
                "store": store,
                "agent_id": "mcp:user:short",
                "idle_timeout": 0.05,
            }
        )
        await server.repl("x = 41", session())
        first = legion.lookup("mcp:user:short")
        await asyncio.wait_for(first.wait(), 1)
        assert "42" in await server.repl("x + 1", session())
        assert legion.lookup("mcp:user:short") is not first

    async def test_a_step_that_cannot_be_saved_is_an_error_and_is_forgotten(self):
        store = RecordingStore()
        server = user_server(store)
        heidi = session(**{"x-user": "heidi"})
        await server.repl("x = 1", heidi)
        store.fail_saves = True
        with pytest.raises(EvalError, match="The code ran, but the step could not be saved"):
            await server.repl("x = 2", heidi)
        store.fail_saves = False
        assert "```\n1\n```" in await server.repl("x", heidi)
        usage = (await store.get("mcp:user:heidi")).usage
        assert [entry["message_index"] for entry in usage] == [0, None, 2]

    async def test_ending_a_session_leaves_a_named_agent_running(self):
        server = user_server(RecordingStore())
        await server.repl("1", session(**{"x-user": "erin"}))
        await server.end_session("session-1")
        assert legion.lookup("mcp:user:erin").running

    async def test_a_named_agent_of_another_class_refuses_calls(self):
        store = RecordingStore()
        await legion.start(VaultAgent, store=store, agent_id="mcp:user:preset")
        server = math_server(
            session=lambda context: {"store": store, "agent_id": "mcp:user:preset"}
        )
        with pytest.raises(
            EvalError, match="requires MathAgent; the agent it reached is VaultAgent"
        ):
            await server.repl("1", session())

    async def test_a_stored_conversation_of_another_class_is_not_taken_over(self):
        store = RecordingStore()
        agent = await legion.start(VaultAgent, store=store, agent_id="mcp:user:preset")
        await agent.eval("secret = 42")
        await agent.stop()
        server = math_server(
            session=lambda context: {"store": store, "agent_id": "mcp:user:preset"}
        )
        with pytest.raises(EvalError, match="holds a conversation of tests.support.VaultAgent"):
            await server.repl("secret", session())
        assert (await store.get("mcp:user:preset")).agent_class == "tests.support.VaultAgent"

    async def test_an_agent_another_process_is_running_a_turn_of_is_an_error(self):
        store = ClaimingStore()
        store.elsewhere.add("mcp:user:busy")
        server = math_server(session=lambda context: {"store": store, "agent_id": "mcp:user:busy"})
        with pytest.raises(EvalError, match="Another process is running a turn"):
            await server.repl("1", session())
        assert store.writes == [] and legion.lookup("mcp:user:busy") is None

    async def test_an_agent_keeps_the_last_40_messages_and_its_usage_follows_them(self):
        store = RecordingStore()
        server = math_server(session=lambda context: {"store": store, "agent_id": "mcp:user:long"})
        for index in range(25):
            await server.repl(f"step = {index}", session())
        state = (await store.get("mcp:user:long")).conversation_state
        assert len(state.messages) == 40
        assert '"step = 5"' in state.messages[0].content
        usage = (await store.get("mcp:user:long")).usage
        assert [entry["message_index"] for entry in usage] == [None] * 5 + list(range(0, 40, 2))
        assert len(legion.lookup("mcp:user:long").messages) == 41

    async def test_variables_are_held_to_a_megabyte_unless_settings_say_otherwise(self):
        roomy = type(
            "RoomyAgent",
            (MathAgent,),
            {"__doc__": "Roomy.", "config": {"max_bindings_bytes": None}},
        )
        big = "x = 'a' * 2_000_000\nlen(x)"
        with pytest.raises(EvalError, match="over the 1000000 byte limit"):
            await math_server().repl(big, session("tight"))
        assert "2000000" in await MCPServer(roomy, name="r", version="1").repl(big, session("a"))
        lifted = math_server(session=lambda context: {"max_bindings_bytes": 5_000_000})
        assert "2000000" in await lifted.repl(big, session("b"))
        legion.configure(max_bindings_bytes=5_000_000)
        assert "2000000" in await math_server().repl(big, session("c"))

    def test_http_sessions_are_capped_at_100_unless_told_otherwise(self, monkeypatch):
        from mcp.server.lowlevel import Server

        given = []
        serve_http = Server.streamable_http_app

        def recording(self, **options):
            given.append(options.get("max_sessions"))
            return serve_http(self, **options)

        monkeypatch.setattr(Server, "streamable_http_app", recording)
        math_server().streamable_http_app()
        math_server().streamable_http_app(max_sessions=5)
        assert given == [100, 5]

    async def test_session_may_be_async(self):
        async def pick(context):
            return {"vault": {"current_user": context.headers["x-user"]}}

        server = MCPServer(VaultAgent, name="vault", version="1", session=pick)
        assert "ivan" in await server.repl(
            "VaultTool.current_user()", session(**{"x-user": "ivan"})
        )


@pytest.fixture
async def serve():
    """Starts MCP servers on localhost ports and returns their URLs."""
    running = []

    async def start(server: MCPServer, **options) -> str:
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        app = server.streamable_http_app(**options)
        http = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
        task = asyncio.create_task(http.serve(sockets=[listener]))
        while not http.started:
            await asyncio.sleep(0.01)
        running.append((http, task))
        return f"http://127.0.0.1:{port}/mcp"

    yield start
    for http, task in running:
        http.should_exit = True
        await task


@contextlib.asynccontextmanager
async def with_headers(url: str, headers: dict[str, str]):
    """A client whose every request carries `headers`."""
    async with (
        httpx2.AsyncClient(headers=headers, timeout=10) as http_client,
        Client(streamable_http_client(url, http_client=http_client)) as client,
    ):
        yield client


def modern_call(url: str, code: str, session_id: str | None) -> tuple[int, str]:
    """A `repl` call on the 2026-07-28 revision, which the SDK serves without a session check."""
    version = "2026-07-28"
    body = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "repl",
            "arguments": {"code": code},
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": version,
                "io.modelcontextprotocol/clientCapabilities": {},
            },
        },
    }
    headers = {
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": version,
        "mcp-method": "tools/call",
        "mcp-name": "repl",
    }
    if session_id is not None:
        headers["mcp-session-id"] = session_id
    response = httpx2.post(url, content=json.dumps(body), headers=headers, timeout=10)
    return response.status_code, response.text


def text_of(result) -> str:
    return result.content[0].text


def initialize(url: str, **headers) -> tuple[int, str]:
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "raw", "version": "1"},
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
            **headers,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


class TestOverHttp:
    async def test_a_client_connects_lists_the_tools_and_calls_help_and_repl(self, serve):
        server = math_server()
        url = await serve(server)
        async with Client(url) as client:
            assert client.server_info.name == "math" and client.server_info.version == "1.2.3"
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert sorted(tools) == ["help", "repl"]
            assert tools["repl"].input_schema["required"] == ["code"]
            assert "required" not in tools["help"].input_schema
            assert tools["repl"].description == server.repl_description

            listing = await client.call_tool("help", {})
            assert not listing.is_error and "- `MathTool` -" in text_of(listing)
            reference = await client.call_tool("help", {"tool": "MathTool"})
            assert "### MathTool" in text_of(reference)

            first = await client.call_tool("repl", {"code": "x = MathTool.random_add(1, 0)"})
            assert not first.is_error
            second = await client.call_tool("repl", {"code": "x + 1"})
            assert "984" in text_of(second) and "Available variables: `x`" in text_of(second)

            failed = await client.call_tool("repl", {"code": "x +"})
            assert failed.is_error and "SyntaxError" in text_of(failed)
            missing = await client.call_tool("repl", {})
            assert missing.is_error

    async def test_initialize_returns_the_server_info_and_the_instructions(self, serve):
        url = await serve(math_server(), json_response=True)
        status, body = await asyncio.to_thread(initialize, url)
        result = json.loads(body)["result"]
        assert status == 200
        assert result["serverInfo"]["name"] == "math" and result["serverInfo"]["version"] == "1.2.3"
        assert "An agent that does math." in result["instructions"]
        assert "`repl`" in result["instructions"]

    async def test_sessions_do_not_share_variables_and_end_with_their_client(self, serve):
        server = math_server()
        url = await serve(server)
        async with Client(url) as first, Client(url) as second:
            await first.call_tool("repl", {"code": "x = 1"})
            other = await second.call_tool("repl", {"code": "x"})
            assert other.is_error and "NameError" in text_of(other)
            assert len(server._anonymous) == 2
        await wait_until(lambda: server._anonymous == {} and legion.agent._agents == {})

    async def test_a_session_id_the_sdk_did_not_check_reaches_no_sessions_agent(self, serve):
        sessions = []

        def pick(context):
            sessions.append(context.session_id)
            return {}

        server = math_server(session=pick)
        url = await serve(server, json_response=True)
        async with Client(url) as client:
            await client.call_tool("repl", {"code": "secret = 'alice'"})
            [alice] = sessions
            status, text = await asyncio.to_thread(modern_call, url, "secret", alice)
            assert status == 200 and "NameError" in text and "'alice'" not in text
            for index in range(3):
                await asyncio.to_thread(modern_call, url, "y = 1", f"made-up-{index}")
            assert sessions[1:] == [None] * 4
            assert list(server._anonymous) == [alice]

    async def test_a_delete_the_sdk_refuses_leaves_the_session_running(self, serve):
        from mcp.server.auth.provider import AccessToken
        from mcp.server.auth.settings import AuthSettings

        class Verifier:
            async def verify_token(self, token):
                if token != "good-token":
                    return None
                return AccessToken(token=token, client_id="client", scopes=["repl"], subject="judy")

        sessions = []
        server = math_server(session=lambda context: sessions.append(context.session_id) or {})
        url = await serve(
            server,
            token_verifier=Verifier(),
            auth=AuthSettings(
                issuer_url="https://auth.example.com",
                resource_server_url="http://127.0.0.1/mcp",
                required_scopes=["repl"],
                validate_token_resource=False,
            ),
        )
        async with with_headers(url, {"authorization": "Bearer good-token"}) as client:
            await client.call_tool("repl", {"code": "x = 1"})
            refused = await asyncio.to_thread(
                httpx2.delete, url, headers={"mcp-session-id": sessions[0]}, timeout=5
            )
            assert refused.status_code == 401
            assert server.anonymous_agent(sessions[0]) is not None
            assert "```\n1\n```" in text_of(await client.call_tool("repl", {"code": "x"}))

    async def test_tools_read_what_session_put_in_the_vault(self, serve):
        seen = []

        def pick(context):
            seen.append(context)
            return {"vault": {"current_user": context.headers.get("x-user")}}

        url = await serve(MCPServer(VaultAgent, name="vault", version="1", session=pick))
        async with with_headers(url, {"x-user": "ivan"}) as client:
            result = await client.call_tool("repl", {"code": "VaultTool.current_user()"})
            assert "ivan" in text_of(result)
        assert seen[0].session_id and seen[0].access_token is None

    async def test_a_call_past_the_request_timeout_is_a_tool_error(self, serve):
        url = await serve(MCPServer(SlowAgent, name="impatient", version="1", request_timeout=0.2))
        async with Client(url) as client:
            result = await client.call_tool("repl", {"code": "await SlowTool.wait(1)"})
            assert result.is_error and "timed out after 200 ms" in text_of(result)

    async def test_a_page_on_another_site_is_refused_and_local_ones_are_served(self, serve):
        url = await serve(math_server(), json_response=True)
        status, body = await asyncio.to_thread(initialize, url, origin="http://evil.example:4000")
        assert status == 403 and "http://evil.example:4000 is not allowed" in body
        for origin in ("http://localhost:6274", "http://127.0.0.1:3000", "http://[::1]:8080"):
            status, _ = await asyncio.to_thread(initialize, url, origin=origin)
            assert status == 200, origin

    async def test_listed_origins_are_served_and_any_serves_every_one(self, serve):
        listed = await serve(
            math_server(), json_response=True, allowed_origins=["https://app.example.com"]
        )
        assert (await asyncio.to_thread(initialize, listed, origin="https://app.example.com"))[
            0
        ] == 200
        assert (await asyncio.to_thread(initialize, listed, origin="https://app.example.com:8443"))[
            0
        ] == 403
        open_to_all = await serve(math_server(), json_response=True, allowed_origins="any")
        assert (await asyncio.to_thread(initialize, open_to_all, origin="http://evil.example"))[
            0
        ] == 200

    async def test_serving_without_a_token_verifier_warns_once(self, caplog):
        server = math_server()
        with caplog.at_level(logging.WARNING, logger="legion"):
            server.streamable_http_app()
            server.streamable_http_app()
        assert caplog.text.count("without a token_verifier") == 1

    async def test_a_bearer_token_reaches_session_as_the_access_token(self, serve):
        from mcp.server.auth.provider import AccessToken
        from mcp.server.auth.settings import AuthSettings

        class Verifier:
            async def verify_token(self, token):
                if token != "good-token":
                    return None
                return AccessToken(token=token, client_id="client", scopes=["repl"], subject="judy")

        def pick(context):
            return {"vault": {"current_user": context.access_token.subject}}

        server = MCPServer(VaultAgent, name="vault", version="1", session=pick)
        url = await serve(
            server,
            token_verifier=Verifier(),
            auth=AuthSettings(
                issuer_url="https://auth.example.com",
                resource_server_url="http://127.0.0.1/mcp",
                required_scopes=["repl"],
                validate_token_resource=False,
            ),
        )
        status, _ = await asyncio.to_thread(initialize, url)
        assert status == 401
        async with with_headers(url, {"authorization": "Bearer good-token"}) as client:
            result = await client.call_tool("repl", {"code": "VaultTool.current_user()"})
            assert "judy" in text_of(result)


class TestWithoutHttp:
    async def test_a_client_connected_in_process_shares_one_agent(self):
        server = math_server()
        async with Client(server.protocol_server()) as client:
            assert "- `MathTool` -" in text_of(await client.call_tool("help", {}))
            await client.call_tool("repl", {"code": "x = 2"})
            assert "```\n4\n```" in text_of(await client.call_tool("repl", {"code": "x * 2"}))
        assert server.anonymous_agent(None).running
        await server.end_session(None)

    async def test_a_round_trip_over_stdio(self):
        import pathlib
        import sys

        from mcp import StdioServerParameters

        project = pathlib.Path(__file__).parent.parent
        parameters = StdioServerParameters(
            command=sys.executable, args=["-m", "tests.stdio_server"], cwd=str(project)
        )
        async with Client(parameters) as client:
            assert client.server_info.name == "math-stdio"
            tools = sorted(tool.name for tool in (await client.list_tools()).tools)
            assert tools == ["help", "repl"]
            await client.call_tool("repl", {"code": "x = MathTool.random_add(1, 0)"})
            result = await client.call_tool("repl", {"code": "x + 1"})
            assert not result.is_error and "984" in text_of(result)
