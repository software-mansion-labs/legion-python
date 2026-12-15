"""Request context: it reaches tools wherever an agent runs, and never the generated code.

The application's own context variables and Legion's vault both follow each
call to an agent, through sub-agents, parallel runs and evaluations.
"""

from __future__ import annotations

import asyncio
import contextvars

import pytest

import legion
from legion import Agent, AgentTool, EvalError, Tool, vault
from tests.conftest import continue_with, reply, run_code

connection: contextvars.ContextVar[str] = contextvars.ContextVar("connection", default="none")
ASK = "ConnectionTool.connection()"


class ConnectionTool(Tool):
    """Reports which database connection its request was given."""

    def connection(self):
        return connection.get()

    async def connection_later(self):
        await asyncio.sleep(0)
        return connection.get()

    def user(self):
        return vault.get("current_user")

    def agent_ids(self):
        agent = legion.current_agent()
        return [agent.agent_id, agent.parent_agent_id]


class ConnectionAgent(Agent):
    """Agent that asks for its database connection."""

    tools = [ConnectionTool]


class OwnerAgent(Agent):
    """Agent that delegates to a sub-agent."""

    tools = [AgentTool(agents=[ConnectionAgent])]


def told(model, request=-1):
    """What the model was told last: the result of the code it ran."""
    return model.requests[request]["messages"][-1].content


class TestContextVariables:
    async def test_an_agent_from_start_sees_the_starters_context(self, model):
        connection.set("test-connection")
        model.answers(continue_with(ASK), reply("done"))
        agent = await legion.start(ConnectionAgent)
        assert await agent.call("go") == "done"
        assert "'test-connection'" in told(model)

    async def test_an_agent_from_execute_sees_the_callers_context(self, model):
        connection.set("test-connection")
        model.answers(continue_with("await ConnectionTool.connection_later()"), reply("done"))
        assert await legion.execute(ConnectionAgent, "go") == "done"
        assert "'test-connection'" in told(model)

    async def test_a_sub_agent_sees_it_too(self, model):
        connection.set("test-connection")
        model.answers(
            continue_with("await AgentTool.call(ConnectionAgent, 'go')"),
            continue_with(ASK),
            reply("done"),
            reply("done"),
        )
        assert await legion.execute(OwnerAgent, "go") == "done"
        assert "'test-connection'" in told(model, 2)

    async def test_parallel_runs_each_see_it(self, model):
        connection.set("test-connection")
        model.answers_with(
            lambda messages: (
                reply("done") if messages[-1].type == "eval_result" else continue_with(ASK)
            )
        )
        await legion.parallel([(ConnectionAgent, "a"), (ConnectionAgent, "b")])
        results = [
            request["messages"][-1].content
            for request in model.requests
            if request["messages"][-1].type == "eval_result"
        ]
        assert len(results) == 2 and all("'test-connection'" in result for result in results)

    async def test_each_call_sees_its_callers_context_not_the_starters(self, model):
        connection.set("at-start")
        agent = await legion.start(ConnectionAgent)
        connection.set("at-eval")
        assert "'at-eval'" in await agent.eval(ASK)
        connection.set("at-message")
        model.answers(continue_with(ASK), reply("done"))
        assert await agent.call("go") == "done"
        assert "'at-message'" in told(model)

    async def test_concurrent_requests_do_not_see_each_others_context(self, model):
        async def request(name):
            connection.set(name)
            agent = await legion.start(ConnectionAgent)
            await asyncio.sleep(0.01)
            return await agent.eval("await ConnectionTool.connection_later()")

        first, second = await asyncio.gather(request("first"), request("second"))
        assert "'first'" in first and "'second'" in second


class TestVault:
    async def test_values_put_before_a_run_reach_its_tools(self, model):
        vault.put("current_user", "alice")
        model.answers(run_code("ConnectionTool.user()"))
        assert await legion.execute(ConnectionAgent, "who?") == "alice"

    async def test_values_given_at_start_reach_the_tools(self):
        agent = await legion.start(ConnectionAgent, vault={"current_user": "bob"})
        assert "'bob'" in await agent.eval("ConnectionTool.user()")
        assert vault.get("current_user") is None

    async def test_sub_agents_inherit_the_vault(self, model):
        vault.put("current_user", "alice")
        model.answers(
            run_code("await AgentTool.call(ConnectionAgent, 'who?')"),
            run_code("ConnectionTool.user()"),
        )
        assert await legion.execute(OwnerAgent, "delegate") == "alice"

    async def test_a_long_lived_sub_agent_acts_for_whoever_calls_it(self, model):
        model.answers_with(lambda messages: run_code("ConnectionTool.user()"))
        owner = await legion.start(OwnerAgent)
        await owner.eval(
            "worker = await AgentTool.start(ConnectionAgent)\n1", vault={"current_user": "alice"}
        )
        text = await owner.eval(
            "await AgentTool.call(worker, 'who?')", vault={"current_user": "bob"}
        )
        assert "'bob'" in text and "alice" not in text

    async def test_values_given_at_start_hold_for_every_caller(self):
        agent = await legion.start(ConnectionAgent, vault={"current_user": "bob"})
        vault.put("current_user", "mallory")
        assert "'bob'" in await agent.eval("ConnectionTool.user()")

    async def test_scope_holds_for_the_block_only(self):
        with vault.scope({"current_user": "temporary"}):
            assert vault.get("current_user") == "temporary"
            assert vault.snapshot() == {"current_user": "temporary"}
        assert vault.get("current_user", "nobody") == "nobody"

    async def test_generated_code_cannot_read_or_change_the_vault(self):
        vault.put("current_user", "alice")
        vault.put("api_key", "sk-secret")
        agent = await legion.start(ConnectionAgent)
        for code in (
            "vault",
            "import legion",
            "from legion import vault",
            "current_user",
            "api_key",
            "ConnectionTool.vault",
            "[*locals()]",
            "[*globals()]",
            "import contextvars",
            "import os\nos.environ",
        ):
            try:
                text = await agent.eval(code)
            except EvalError as error:
                text = str(error)
            assert "sk-secret" not in text and "alice" not in text, code
        assert "'alice'" in await agent.eval("ConnectionTool.user()")


class TestCurrentAgent:
    async def test_a_tool_learns_which_agent_runs_it(self):
        agent = await legion.start(ConnectionAgent)
        assert f"['{agent.agent_id}', None]" in await agent.eval("ConnectionTool.agent_ids()")
        assert legion.current_agent() is None

    async def test_a_sub_agent_knows_its_parent(self, model):
        model.answers(run_code("ConnectionTool.agent_ids()"))
        owner = await legion.start(OwnerAgent)
        text = await owner.eval("await AgentTool.call(ConnectionAgent, 'ids?')")
        assert f"'{owner.agent_id}']" in text

    async def test_a_caller_cannot_pose_as_another_agent_through_the_vault(self):
        agent = await legion.start(ConnectionAgent)
        text = await agent.eval("ConnectionTool.agent_ids()", vault={"agent_id": "forged"})
        assert agent.agent_id in text and "forged" not in text

    async def test_telemetry_carries_the_agent_and_parent_ids(self, model, events):
        model.answers(reply("child done"))
        owner = await legion.start(OwnerAgent)
        await owner.eval("await AgentTool.call(ConnectionAgent, 'hi')")
        child_events = [
            metadata
            for name, _, metadata in events
            if metadata.get("parent_agent_id") == owner.agent_id
        ]
        assert {metadata["agent"] for metadata in child_events} == {ConnectionAgent}
        assert any(
            name == "legion.llm.request.stop"
            for name, _, metadata in events
            if metadata in child_events
        )
        with pytest.raises(StopIteration):
            next(metadata for name, _, metadata in events if "agent_id" not in metadata)
