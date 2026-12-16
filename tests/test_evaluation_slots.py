"""Evaluation slots: how many evaluations run at once, who waits, and what holds a slot."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from types import SimpleNamespace

import pytest

import legion
from legion import Agent, AgentTool, EvalError, Tool, evaluation_slots, telemetry
from legion.evaluation_slots import Claim, GivenUp, slot_for
from tests.conftest import run_code
from tests.support import wait_until

DID_NOT_RUN = (
    "evaluation timed out after {timeout} seconds waiting for the host, which runs as many "
    "evaluations as it may; it did not run, so try again"
)


class BlockingTool(Tool):
    """Blocks a thread until the test opens the gate it names, or waits until it is cancelled."""

    gates: dict[str, threading.Event] = {}
    entered: list[str] = []
    cancelled = asyncio.Event()

    def block(self, name):
        gate = BlockingTool.gates[name]
        BlockingTool.entered.append(name)
        gate.wait(10)
        return name

    async def hang(self):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            BlockingTool.cancelled.set()
            raise


class BlockingAgent(Agent):
    """Agent whose tool calls outlive its evaluations."""

    tools = [BlockingTool]
    config = {"sandbox_timeout": 0.3}


class LeafAgent(Agent):
    """Answers with code of its own."""


class DelegatingAgent(Agent):
    """Hands its work to sub-agents."""

    tools = [AgentTool(agents=[LeafAgent])]


@pytest.fixture(autouse=True)
def gates():
    BlockingTool.gates = {name: threading.Event() for name in ("first", "late")}
    BlockingTool.entered = []
    BlockingTool.cancelled = asyncio.Event()
    yield BlockingTool.gates
    # Threads left blocked would starve the tool thread pool of later tests.
    for gate in BlockingTool.gates.values():
        gate.set()


def an_agent(agent_id, parent_agent_id=None):
    return SimpleNamespace(agent_id=agent_id, parent_agent_id=parent_agent_id)


def pool():
    return evaluation_slots._pool()


async def hold(agent, entered, release, timeout=5.0, claim=None):
    async with slot_for(agent, timeout, claim):
        entered.set()
        await release.wait()


def start_holding(agent, timeout=5.0, claim=None, context=None):
    entered, release = asyncio.Event(), asyncio.Event()
    task = asyncio.get_running_loop().create_task(
        hold(agent, entered, release, timeout, claim), context=context
    )
    return task, entered, release


class TestCaps:
    async def test_the_process_runs_one_evaluation_per_cpu_and_a_principal_half(self, monkeypatch):
        monkeypatch.setattr(evaluation_slots, "_cpus", lambda: 6)
        assert pool().process.limits() == (6, 3)
        monkeypatch.setattr(evaluation_slots, "_cpus", lambda: 1)
        assert pool().process.limits() == (1, 1)
        legion.configure(max_concurrent_evaluations=16, max_evaluations_per_principal=4)
        assert pool().process.limits() == (16, 4)
        legion.configure(max_concurrent_evaluations=None, max_evaluations_per_principal=None)
        assert pool().process.limits() == (1, 1)

    @pytest.mark.parametrize(
        "name", ["max_concurrent_evaluations", "max_evaluations_per_principal"]
    )
    def test_the_caps_are_positive_integers(self, name):
        for value in (0, -1, True, 1.5, "2"):
            with pytest.raises(ValueError, match=f"expected {name} to be a positive integer"):
                legion.configure(**{name: value})

    async def test_an_evaluation_waits_for_a_slot_and_gets_what_is_left_of_its_timeout(self):
        legion.configure(max_concurrent_evaluations=1)
        holder, entered, release = start_holding(an_agent("holder"))
        await entered.wait()
        remaining = []

        async def wait_for_slot():
            async with slot_for(an_agent("waiter"), 5.0) as timeout:
                remaining.append(timeout)

        waiter = asyncio.create_task(wait_for_slot())
        await wait_until(lambda: len(pool().waiting) == 1)
        release.set()
        await asyncio.wait_for(waiter, 5)
        await holder
        assert 0 < remaining[0] < 5.0

    async def test_no_slot_in_time_means_the_code_does_not_run(self):
        legion.configure(max_concurrent_evaluations=1)
        holder, entered, release = start_holding(an_agent("holder"))
        await entered.wait()
        ran = False
        with pytest.raises(EvalError) as raised:
            async with slot_for(an_agent("late"), 0.1):
                ran = True
        assert str(raised.value) == DID_NOT_RUN.format(timeout="0.1")
        assert not ran and pool().waiting == []
        release.set()
        await holder

    async def test_a_principal_at_its_cap_waits_and_others_go_ahead_of_it(self):
        legion.configure(max_concurrent_evaluations=2, max_evaluations_per_principal=1)
        first, first_entered, first_release = start_holding(
            an_agent("alice-1"), claim=Claim("alice")
        )
        await first_entered.wait()
        second, second_entered, second_release = start_holding(
            an_agent("alice-2"), claim=Claim("alice")
        )
        await wait_until(lambda: len(pool().waiting) == 1)
        async with slot_for(an_agent("bob"), 1.0, Claim("bob")):
            assert not second_entered.is_set()
        first_release.set()
        await asyncio.wait_for(second_entered.wait(), 5)
        second_release.set()
        await asyncio.gather(first, second)

    async def test_evaluations_without_a_principal_have_no_cap_of_their_own(self):
        legion.configure(max_concurrent_evaluations=3, max_evaluations_per_principal=1)
        holders = [start_holding(an_agent(f"anyone-{index}")) for index in range(3)]
        for _task, entered, _release in holders:
            await asyncio.wait_for(entered.wait(), 5)
        for _task, _entered, release in holders:
            release.set()
        await asyncio.gather(*(task for task, _entered, _release in holders))

    async def test_a_share_caps_its_evaluations_within_the_process(self):
        legion.configure(max_concurrent_evaluations=4)
        share = evaluation_slots.Share(1, None)
        holder, entered, release = start_holding(an_agent("shared-1"), claim=Claim(None, share))
        await entered.wait()
        with pytest.raises(EvalError, match="did not run"):
            async with slot_for(an_agent("shared-2"), 0.1, Claim(None, share)):
                pass
        async with slot_for(an_agent("outside"), 1.0):
            pass
        release.set()
        await holder


class TestWaiting:
    async def test_a_waiter_cancelled_as_a_slot_frees_leaves_it_to_the_next(self):
        legion.configure(max_concurrent_evaluations=1)
        holder, entered, release = start_holding(an_agent("alice"))
        await entered.wait()
        waiter, waiter_entered, _waiter_release = start_holding(an_agent("bob"))
        await wait_until(lambda: len(pool().waiting) == 1)
        # In one pass, before the waiter's task runs again: the holder's
        # evaluation ends, granting it the slot, and it is cancelled.
        release.set()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        await holder
        assert not waiter_entered.is_set()
        async with asyncio.timeout(1), slot_for(an_agent("carol"), 1.0):
            pass

    async def test_a_claim_given_up_while_waiting_never_runs_and_frees_its_place(self):
        legion.configure(max_concurrent_evaluations=1)
        holder, entered, release = start_holding(an_agent("holder"))
        await entered.wait()
        claim = Claim()
        waiter, waiter_entered, _waiter_release = start_holding(
            an_agent("waiter"), timeout=60, claim=claim
        )
        await wait_until(lambda: len(pool().waiting) == 1)
        assert claim.give_up() is False
        with pytest.raises(GivenUp, match="given up before its code ran"):
            await asyncio.wait_for(waiter, 5)
        assert not waiter_entered.is_set() and pool().waiting == []
        release.set()
        await holder
        async with asyncio.timeout(1), slot_for(an_agent("next"), 1.0):
            pass

    async def test_a_call_given_up_while_waiting_leaves_its_agent_idle(self):
        legion.configure(max_concurrent_evaluations=1)
        store = legion.InMemoryStore()
        policy = legion.Policy(window_seconds=60, max_running_agents=1)
        limit = legion.RateLimit(
            limiter=legion.InMemoryRateLimiter(store), rules=[legion.Rule({"user": "u1"}, policy)]
        )
        agent = await legion.start(LeafAgent, store=store, agent_id="given-up", rate_limit=limit)
        holder, entered, release = start_holding(an_agent("holder"))
        await entered.wait()
        claim = Claim("u1")
        call = asyncio.create_task(agent.eval("1 + 1", _slot=claim))
        await wait_until(lambda: len(pool().waiting) == 1)
        assert claim.give_up() is False
        with pytest.raises(GivenUp):
            await asyncio.wait_for(call, 5)
        release.set()
        await holder
        assert (await store.get("given-up")).status == "idle"
        other = await legion.start(LeafAgent, store=store, agent_id="other", rate_limit=limit)
        assert "```\n4\n```" in await other.eval("2 + 2")
        await asyncio.gather(agent.stop(), other.stop())

    async def test_an_evaluation_cancelled_while_waiting_is_not_charged(self):
        legion.configure(max_concurrent_evaluations=1)
        store = legion.InMemoryStore()
        policy = legion.Policy(window_seconds=60, max_evals=1)
        limit = legion.RateLimit(
            limiter=legion.InMemoryRateLimiter(store), rules=[legion.Rule({"user": "u1"}, policy)]
        )
        agent = await legion.start(LeafAgent, store=store, agent_id="cancelled", rate_limit=limit)
        holder, entered, release = start_holding(an_agent("holder"))
        await entered.wait()
        call = asyncio.create_task(agent.eval("1 + 1"))
        await wait_until(lambda: len(pool().waiting) == 1)
        agent.cancel()
        with pytest.raises(legion.NotRunning):
            await asyncio.wait_for(call, 5)
        release.set()
        await holder
        assert (await store.get("cancelled")).status == "idle"
        other = await legion.start(LeafAgent, store=store, agent_id="other", rate_limit=limit)
        assert "```\n4\n```" in await other.eval("2 + 2")
        await other.stop()

    async def test_a_claim_given_up_after_its_code_started_says_so(self):
        claim = Claim()
        async with slot_for(an_agent("started"), 1.0, claim):
            assert claim.give_up() is True
        with pytest.raises(GivenUp):
            async with slot_for(an_agent("again"), 1.0, claim):
                pass


class TestSharing:
    async def test_work_started_inside_an_evaluation_runs_on_its_slot(self):
        legion.configure(max_concurrent_evaluations=1)
        async with slot_for(an_agent("parent"), 1.0):
            inner, entered, release = start_holding(an_agent("unrelated"), timeout=0.1)
            await asyncio.wait_for(entered.wait(), 1)
            release.set()
            await inner

    async def test_a_sub_agent_runs_on_its_parents_slot_while_the_parent_evaluates(self):
        legion.configure(max_concurrent_evaluations=1)
        async with slot_for(an_agent("parent"), 1.0):
            child, entered, release = start_holding(
                an_agent("child", "parent"), timeout=0.1, context=contextvars.Context()
            )
            await asyncio.wait_for(entered.wait(), 1)
            release.set()
            await child

    async def test_an_event_loop_on_another_thread_takes_slots_of_its_own(self):
        legion.configure(max_concurrent_evaluations=1)

        async def nested(outer):
            finished = evaluation_slots.tool_call_started("Tool.method")
            users = outer.users
            finished()
            async with slot_for(an_agent("nested"), 1.0):
                return users, evaluation_slots._held.get().pool is pool()

        async with slot_for(an_agent("outer"), 1.0):
            outer = evaluation_slots._held.get()
            assert await asyncio.to_thread(asyncio.run, nested(outer)) == (1, True)
            assert outer.users == 1

    async def test_a_waiting_sub_agent_joins_its_parents_slot_once_the_parent_gets_one(self):
        legion.configure(max_concurrent_evaluations=1)
        other, other_entered, other_release = start_holding(an_agent("other"))
        await other_entered.wait()
        parent, parent_entered, parent_release = start_holding(an_agent("parent"))
        await wait_until(lambda: len(pool().waiting) == 1)
        child, child_entered, child_release = start_holding(
            an_agent("child", "parent"), context=contextvars.Context()
        )
        await wait_until(lambda: len(pool().waiting) == 2)
        other_release.set()
        await asyncio.wait_for(asyncio.gather(parent_entered.wait(), child_entered.wait()), 5)
        assert pool().process._taken == 1
        parent_release.set()
        child_release.set()
        await asyncio.gather(other, parent, child)
        assert pool().process._taken == 0

    async def test_a_parent_waiting_on_sub_agents_does_not_deadlock_on_one_slot(self, model):
        def answer(messages):
            task = messages[-1].content
            if task == "leaf":
                return run_code("6 * 7")
            if task == "one":
                return run_code('await AgentTool.call(LeafAgent, "leaf")')
            return run_code(
                'writer = await AgentTool.start(LeafAgent)\nawait AgentTool.parallel([(LeafAgent, "leaf"), (LeafAgent, "leaf")]) + [await AgentTool.call(writer, "leaf")]'
            )

        model.answers_with(answer)
        legion.configure(max_concurrent_evaluations=1)
        async with asyncio.timeout(20):
            assert await legion.execute(DelegatingAgent, "one") == 42
            assert await legion.execute(DelegatingAgent, "many") == [42, 42, 42]


class TestToolCallsHoldTheSlot:
    async def test_a_thread_still_running_keeps_the_slot_until_it_returns(self, gates):
        legion.configure(max_concurrent_evaluations=1)
        first = await legion.start(BlockingAgent)
        with pytest.raises(EvalError, match=r"evaluation timed out after 0\.3 seconds and was"):
            await first.eval("BlockingTool.block('first')")
        assert BlockingTool.entered == ["first"]

        second = await legion.start(BlockingAgent)
        with pytest.raises(EvalError) as raised:
            await second.eval("1 + 1")
        assert str(raised.value) == DID_NOT_RUN.format(timeout="0.3")

        third = await legion.start(BlockingAgent, sandbox_timeout=10)
        waiting = asyncio.create_task(third.eval("2 + 2"))
        await wait_until(lambda: len(pool().waiting) == 1)
        assert not waiting.done()
        gates["first"].set()
        assert "```\n4\n```" in await asyncio.wait_for(waiting, 5)

    async def test_async_calls_are_cancelled_and_free_the_slot_at_once(self):
        legion.configure(max_concurrent_evaluations=1)
        first = await legion.start(BlockingAgent)
        with pytest.raises(EvalError, match="timed out after 0.3 seconds"):
            await first.eval("await BlockingTool.hang()")
        await asyncio.wait_for(BlockingTool.cancelled.wait(), 1)
        second = await legion.start(BlockingAgent)
        assert "```\n2\n```" in await second.eval("1 + 1")

    async def test_calls_running_a_timeout_after_their_evaluation_are_reported_once(self, gates):
        reports = []
        telemetry.attach(
            "overdue", ["legion.sandbox.tool_calls_overdue"], lambda *event: reports.append(event)
        )
        legion.configure(max_concurrent_evaluations=1)
        agent = await legion.start(BlockingAgent, sandbox_timeout=0.2)
        with pytest.raises(EvalError, match="timed out"):
            await agent.eval("BlockingTool.block('first')")
        await wait_until(lambda: reports)
        gates["first"].set()
        after = await legion.start(BlockingAgent, sandbox_timeout=5)
        assert "```\n1\n```" in await after.eval("1")

        [(_name, measurements, metadata)] = reports
        assert measurements == {"tool_calls": 1}
        assert metadata["agent"] is BlockingAgent and metadata["agent_id"] == agent.agent_id
        assert metadata["running"] == {"BlockingTool.block": 1}

    async def test_calls_that_return_in_time_are_not_reported(self, gates):
        reports = []
        telemetry.attach(
            "overdue", ["legion.sandbox.tool_calls_overdue"], lambda *event: reports.append(event)
        )
        legion.configure(max_concurrent_evaluations=2)
        on_time = await legion.start(BlockingAgent)
        with pytest.raises(EvalError, match="timed out"):
            await on_time.eval("BlockingTool.block('first')")
        gates["first"].set()

        # The later evaluation's report is due after the first one's would be,
        # and timers fire in order, so once it arrives the first had its turn.
        late = await legion.start(BlockingAgent)
        with pytest.raises(EvalError, match="timed out"):
            await late.eval("BlockingTool.block('late')")
        await wait_until(lambda: reports)
        gates["late"].set()
        assert [metadata["agent_id"] for _name, _measurements, metadata in reports] == [
            late.agent_id
        ]
