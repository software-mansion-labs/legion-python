"""Runs composed in code, and conversations picked up again."""

from __future__ import annotations

import asyncio
import logging

import pytest

import legion
from legion import (
    Agent,
    AlreadyStarted,
    InMemoryStore,
    MaxIterationsReached,
    NotRecoverable,
    NotResumable,
    Policy,
    RateLimit,
    Rule,
)
from legion.messages import Message
from legion.store import ConversationState, ExecutorState, Payload
from tests.conftest import continue_with, reply, run_code
from tests.support import ClaimingStore, MathAgent, RecordingStore, VaultAgent, wait_until


class TextAgent(Agent):
    """An agent that processes text."""


class RecoveryAgent(Agent):
    """Agent used to exercise recovery."""


def last_user(messages):
    return next(message.content for message in reversed(messages) if message.type == "user")


async def hang(messages):
    await asyncio.sleep(30)


def crash_process(agent):
    """Ends the agent mid-turn as a crash or a shutdown does, without `Agent.cancel`."""
    agent._task.cancel()


def interrupted(agent_id, agent=RecoveryAgent, **changes):
    payload = Payload(
        agent_id=agent_id,
        agent_class=legion.agent.class_name(agent),
        status="running",
        usage=[],
        conversation_state=ConversationState(
            messages=(Message("user", "recover me"),),
            executor_state=ExecutorState("awaiting_llm", 1, 0),
        ),
    )
    import dataclasses

    return dataclasses.replace(payload, **changes)


class TestParallel:
    async def test_collects_every_result_in_task_order(self, model):
        answers = {"What is 6 * 7?": "42", "Say hello": "hello"}
        model.answers_with(lambda messages: reply(answers[last_user(messages)]))
        results = await legion.parallel([(MathAgent, "What is 6 * 7?"), (TextAgent, "Say hello")])
        assert results == ["42", "hello"]

    async def test_the_agents_run_at_once(self, model):
        together = asyncio.Event()
        waiting = 0

        async def answer(messages):
            nonlocal waiting
            waiting += 1
            if waiting == 2:
                together.set()
            await asyncio.wait_for(together.wait(), 1)
            return reply("ok")

        model.answers_with(answer)
        assert await legion.parallel([(MathAgent, "a"), (TextAgent, "b")]) == ["ok", "ok"]

    async def test_a_cancelled_run_raises_and_stops_the_others(self, model):
        def answer(messages):
            if last_user(messages) == "quick task":
                return reply("good")
            return continue_with("1 + 1")

        model.answers_with(answer)
        with pytest.raises(MaxIterationsReached):
            await legion.parallel([(MathAgent, "quick task"), (TextAgent, "slow task")])
        await asyncio.sleep(0.05)
        assert legion.agent._agents == {}

    async def test_a_timeout_raises_and_stops_the_agents(self, model):
        async def never(messages):
            await asyncio.sleep(30)

        model.answers_with(never)
        with pytest.raises(TimeoutError):
            await legion.parallel([(MathAgent, "slow")], timeout=0.05)
        await asyncio.sleep(0.05)
        assert legion.agent._agents == {}


class TestPipeline:
    async def test_runs_steps_in_order(self, model):
        model.answers(reply("step 1 done"), reply("step 2 done"))
        result = await legion.pipeline([(MathAgent, "do step 1"), (TextAgent, "do step 2")])
        assert result == "step 2 done"

    async def test_threads_the_previous_result_into_function_steps(self, model):
        model.answers(reply("intermediate"), reply("final"))
        result = await legion.pipeline(
            [(MathAgent, "start"), (TextAgent, lambda previous: f"Process: {previous}")]
        )
        assert result == "final"
        assert last_user(model.requests[1]["messages"]) == "Process: intermediate"

    async def test_stops_at_a_cancelled_step(self, model):
        model.answers_with(lambda messages: continue_with("1 + 1"))
        ran_after = []
        with pytest.raises(MaxIterationsReached):
            await legion.pipeline(
                [(MathAgent, "will cancel"), (TextAgent, lambda previous: ran_after.append(1))]
            )
        assert ran_after == []

    async def test_a_task_must_be_text_or_a_function(self):
        with pytest.raises(TypeError, match="expected a step's task to be text or a function"):
            await legion.pipeline([(MathAgent, 42)])


class TestResume:
    async def test_returns_the_running_agent_while_it_is_alive(self):
        store = InMemoryStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        assert await legion.resume("a", store=store) is agent

    async def test_checks_the_given_store_before_a_running_agent(self):
        store = InMemoryStore()
        await legion.start(MathAgent, store=store, agent_id="a")
        with pytest.raises(NotResumable):
            await legion.resume("a", store=InMemoryStore())

    async def test_restarts_a_stopped_conversation_from_its_stored_class(self, model):
        model.answers(reply("Paris"))
        store = InMemoryStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("What is the capital of France?")
        await agent.stop()

        revived = await legion.resume("a", store=store)
        assert revived is not agent and isinstance(revived, MathAgent)
        assert [message.type for message in revived.messages] == ["system", "user", "assistant"]
        assert len(model.requests) == 1

    async def test_needs_a_stored_agent_class(self):
        store = InMemoryStore()
        await store.save(Payload("a"))
        for agent_id in ("a", "ghost"):
            with pytest.raises(NotResumable):
                await legion.resume(agent_id, store=store)

    async def test_a_stored_class_name_imports_nothing(self, monkeypatch):
        import sys

        store = InMemoryStore()
        await store.save(Payload(agent_id="forged", agent_class="xml.dom.minidom.Anything"))
        monkeypatch.delitem(sys.modules, "xml.dom.minidom", raising=False)
        with pytest.raises(
            NotResumable,
            match="names the class xml.dom.minidom.Anything, which no module imported so far",
        ):
            await legion.resume("forged", store=store)
        assert "xml.dom.minidom" not in sys.modules

    async def test_resume_and_recover_need_a_store(self):
        with pytest.raises(ValueError, match=r"resume\(\) requires a store"):
            await legion.resume("missing-store")
        with pytest.raises(ValueError, match=r"recover\(\) requires a store"):
            await legion.recover("missing-store")

    async def test_an_awaiting_llm_checkpoint_resumes_with_one_request(self, model):
        store = RecordingStore()
        await store.save(interrupted("a", MathAgent))
        model.answers(reply("done"))
        agent = await legion.resume("a", store=store)
        await wait_until(lambda: store.statuses("a")[-1:] == ["idle"])
        assert len(model.requests) == 1
        assert (await store.state("a")).executor_state is None
        assert agent.running

    async def test_a_completing_checkpoint_resumes_without_a_request(self, model):
        store = RecordingStore()
        state = ConversationState(
            messages=(Message("user", "compute"),),
            executor_state=ExecutorState("completing", 1, 0),
        )
        await store.save(interrupted("a", MathAgent, conversation_state=state))
        await legion.resume("a", store=store)
        await wait_until(lambda: store.statuses("a")[-1:] == ["idle"])
        assert model.requests == []

    async def test_a_conversation_an_outside_model_drove_resumes_without_a_request(self, model):
        store = InMemoryStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.eval("x = 1")
        await agent.stop()

        resumed = await legion.resume("a", store=store)
        await asyncio.sleep(0.05)
        assert [message.type for message in resumed.messages] == [
            "system",
            "assistant",
            "eval_result",
        ]
        assert model.requests == []
        await resumed.stop()

        payload = await store.get("a")
        await store.save(Payload("a", status="running"))
        assert payload is not None
        with pytest.raises(NotRecoverable):
            await legion.recover("a", store=store)

    async def test_a_resumed_run_is_not_rate_limited_at_its_start(self, model):
        class Rejecting:
            calls = 0

            async def enforce(self, agent_id, rules):
                Rejecting.calls += 1
                raise AssertionError("a resumed start must not be checked")

        store = InMemoryStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.stop()
        limit = RateLimit(
            limiter=Rejecting(), rules=[Rule({"ip": "x"}, Policy(window_seconds=60, max_agents=1))]
        )
        await legion.resume("a", store=store, rate_limit=limit)
        assert Rejecting.calls == 0


class TestRecover:
    async def test_finishes_an_interrupted_turn_and_stops(self, model):
        store = InMemoryStore()
        await store.save(interrupted("a", MathAgent))
        model.answers(reply("done"))
        assert await legion.recover("a", store=store) is None
        payload = await store.get("a")
        assert payload.status == "idle"
        assert payload.conversation_state.executor_state is None
        assert payload.conversation_state.messages[-1].type == "assistant"
        assert legion.lookup("a") is None

    async def test_a_message_sent_meanwhile_waits_for_the_recovered_turn(self, model):
        store = InMemoryStore()
        await store.save(interrupted("chat-x", MathAgent))
        gate = asyncio.Event()

        async def answer(messages):
            await gate.wait()
            return reply(f"answer to {last_user(messages)}")

        model.answers_with(answer)
        recovery = asyncio.create_task(legion.recover("chat-x", store=store))
        await wait_until(lambda: len(model.requests) == 1)
        assert legion.lookup("chat-x") is None
        answer_task = asyncio.create_task(
            legion.execute(MathAgent, "second question", store=store, agent_id="chat-x")
        )
        await asyncio.sleep(0)
        gate.set()
        assert await answer_task == "answer to second question"
        await recovery
        messages = (await store.get("chat-x")).conversation_state.messages
        assert [message.content for message in messages if message.type == "user"] == [
            "recover me",
            "second question",
        ]

    async def test_refuses_while_an_agent_owns_the_id(self):
        store = InMemoryStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await store.save(interrupted("a", MathAgent))
        with pytest.raises(AlreadyStarted):
            await legion.recover("a", store=store)
        assert agent.running

    async def test_checks_the_given_store_before_a_running_agent(self):
        store = InMemoryStore()
        await legion.start(MathAgent, store=store, agent_id="a")
        with pytest.raises(NotRecoverable):
            await legion.recover("a", store=InMemoryStore())

    async def test_refuses_anything_but_an_interrupted_turn_of_a_root_agent(self):
        store = InMemoryStore()
        with pytest.raises(NotRecoverable):
            await legion.recover("missing", store=store)
        finished = ConversationState(
            messages=(Message("user", "hi"), Message("assistant", "{}")),
        )
        for suffix, changes in {
            "no-class": {"agent_class": None},
            "idle": {"status": "idle"},
            "child": {"parent_agent_id": "parent"},
            "finished": {"conversation_state": finished},
        }.items():
            await store.save(interrupted(suffix, MathAgent, **changes))
            with pytest.raises(NotRecoverable):
                await legion.recover(suffix, store=store)

    async def test_names_a_stored_class_no_module_defines(self):
        store = InMemoryStore()
        await store.save(interrupted("gone", agent_class="nowhere.MissingAgent"))
        with pytest.raises(
            NotRecoverable, match="names the class nowhere.MissingAgent, which no module"
        ):
            await legion.recover("gone", store=store)

    async def test_finishes_with_the_variables_its_checkpoint_saved(self, model):
        store = RecordingStore("step")
        crashed = asyncio.Event()

        async def crash(messages):
            crashed.set()
            await asyncio.sleep(30)

        model.answers(continue_with("x = 6 * 7"), crash, run_code("x"))
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        agent.cast("compute")
        await crashed.wait()
        crash_process(agent)
        await agent.wait()
        assert (await store.get("a")).status == "running"

        await legion.recover("a", store=store)
        final = await store.state("a")
        assert "42" in final.messages[-1].content
        assert final.bindings is None

    async def test_under_turn_scope_keeps_what_eval_made_and_drops_what_the_turn_made(self, model):
        store = RecordingStore("step")
        crashed = asyncio.Event()

        async def crash(messages):
            crashed.set()
            await asyncio.sleep(30)

        model.answers(continue_with("y = x + 1"), crash, run_code("y"))
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.eval("x = 1")
        agent.cast("compute")
        await crashed.wait()
        crash_process(agent)
        await agent.wait()

        await legion.recover("a", store=store)
        final = await store.state("a")
        assert "```\n2\n```" in final.messages[-1].content
        assert final.bindings["names"] == ["x"]

    async def test_a_normal_start_over_a_checkpoint_abandons_that_turn(self, model):
        store = RecordingStore("step")
        crashed = asyncio.Event()

        async def crash(messages):
            crashed.set()
            await asyncio.sleep(30)

        model.answers(continue_with("y = x + 1"), crash)
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.eval("x = 1")
        agent.cast("compute")
        await crashed.wait()
        crash_process(agent)
        await agent.wait()

        restarted = await legion.start(MathAgent, store=store, agent_id="a")
        assert "(1, False)" in await restarted.eval("x, 'y' in locals()")


class TestClaims:
    async def test_a_resumed_turn_takes_over_the_claim_of_its_start(self, model):
        store = ClaimingStore()
        await store.save(interrupted("a", MathAgent))
        gate = asyncio.Event()

        async def answer(messages):
            await gate.wait()
            return reply("done")

        model.answers(answer)
        store.events.clear()
        agent = await legion.resume("a", store=store)
        await wait_until(lambda: len(model.requests) == 1)
        assert store.held == {"a": 1}
        gate.set()
        await wait_until(lambda: store.held == {})
        assert store.events == ["claim", "save None", "save idle", "release"]
        await agent.stop()

    async def test_a_turn_whose_task_never_ran_releases_its_claim(self, model):
        store = ClaimingStore()
        await store.save(interrupted("a", MathAgent))
        agent = await legion.resume("a", store=store)
        agent._task.cancel()
        await agent.wait()
        await wait_until(lambda: store.held == {})
        assert (await store.get("a")).status == "running"
        assert model.requests == []

    async def test_recovery_skips_a_turn_claimed_elsewhere(self, model, caplog):
        store = ClaimingStore()
        await store.save(interrupted("a"))
        store.elsewhere.add("a")
        with pytest.raises(NotRecoverable, match="another process"):
            await legion.recover("a", store=store)
        with caplog.at_level(logging.INFO, logger="legion"):
            assert await legion.recover_interrupted([store], scan_limit=10) == []
        assert "skipped recovering 'a'" in caplog.text
        assert model.requests == [] and legion.agent._agents == {}

    async def test_cancelling_recover_interrupts_its_turn_and_leaves_it_running(self, model):
        store = ClaimingStore()
        await store.save(interrupted("a"))
        model.answers(hang)
        recovery = asyncio.create_task(legion.recover("a", store=store))
        await wait_until(lambda: len(model.requests) == 1)
        recovery.cancel()
        with pytest.raises(asyncio.CancelledError):
            await recovery
        await wait_until(lambda: legion.agent._agents == {} and store.held == {})
        assert (await store.get("a")).status == "running"


class TestRecoverInterrupted:
    async def test_recovers_what_is_recoverable_in_every_store(self, model):
        first, second = InMemoryStore(), InMemoryStore()
        for store, prefix in ((first, "first"), (second, "second")):
            await store.save(interrupted(f"{prefix}-one"))
            await store.save(interrupted(f"{prefix}-two"))
        model.answers_with(lambda messages: reply("recovered"))

        finished = await legion.recover_interrupted([first, second], scan_limit=2)
        assert sorted(finished) == ["first-one", "first-two", "second-one", "second-two"]
        for store, prefix in ((first, "first"), (second, "second")):
            for suffix in ("one", "two"):
                assert (await store.get(f"{prefix}-{suffix}")).status == "idle"

    async def test_honours_the_scan_and_concurrency_limits(self, model):
        store = InMemoryStore()
        for index in range(4):
            await store.save(interrupted(f"run-{index}"))
        release = asyncio.Semaphore(0)
        under_way = peak = 0

        async def answer(messages):
            nonlocal under_way, peak
            under_way += 1
            peak = max(peak, under_way)
            await release.acquire()
            under_way -= 1
            return reply("recovered")

        model.answers_with(answer)
        recovery = asyncio.create_task(legion.recover_interrupted([store], scan_limit=3))
        await wait_until(lambda: under_way == 3)
        await asyncio.sleep(0.05)
        assert peak == 3
        for _ in range(3):
            release.release()
        assert len(await recovery) == 3

        release.release()
        one_at_a_time = await legion.recover_interrupted([store], scan_limit=10, concurrency=1)
        assert len(one_at_a_time) == 1

    async def test_skips_idle_rows_children_and_interrupted_evals(self, model):
        store = InMemoryStore()
        eval_step = ConversationState(
            messages=(
                Message("assistant", '{"action": "eval_and_continue"}'),
                Message("eval_result", "ok"),
            ),
        )
        unstarted = ConversationState(messages=(Message("user", "recover me"),))
        await store.save(interrupted("eligible"))
        await store.save(interrupted("idle-root", status="idle"))
        await store.save(interrupted("running-child", parent_agent_id="parent"))
        await store.save(interrupted("interrupted-eval", conversation_state=eval_step))
        await store.save(interrupted("unstarted-turn", conversation_state=unstarted))
        model.answers_with(lambda messages: reply("recovered"))

        finished = await legion.recover_interrupted([store], scan_limit=5, concurrency=5)
        assert sorted(finished) == ["eligible", "unstarted-turn"]

    async def test_does_not_warn_about_a_configured_limiter_without_rules(self, model, caplog):
        class Limiter:
            async def enforce(self, agent_id, rules):
                return None

        legion.configure(rate_limiter=Limiter())
        store = InMemoryStore()
        await store.save(interrupted("limited"))
        model.answers(reply("recovered"))
        with caplog.at_level(logging.WARNING, logger="legion"):
            assert await legion.recover_interrupted([store], scan_limit=1) == ["limited"]
        assert "no rules were given" not in caplog.text

    async def test_a_run_that_cannot_be_recovered_is_logged_and_skipped(self, model, caplog):
        store = InMemoryStore()
        await store.save(interrupted("gone", agent_class="nowhere.MissingAgent"))
        await store.save(interrupted("fine"))
        model.answers(reply("recovered"))
        with caplog.at_level(logging.WARNING, logger="legion"):
            assert await legion.recover_interrupted([store], scan_limit=5) == ["fine"]
        assert (
            "skipped recovering 'gone': the conversation stored under 'gone' names the class "
            "nowhere.MissingAgent, which no module imported so far defines"
        ) in caplog.text

    async def test_recovers_each_turn_with_the_start_options_given_for_its_row(self, model):
        store = InMemoryStore()
        for user in ("alice", "bob"):
            await store.save(interrupted(user, VaultAgent))
        seen = []

        def answer(messages):
            if messages[-1].type == "user":
                return continue_with("VaultTool.current_user()")
            seen.append(messages[-1].content)
            return reply("done")

        model.answers_with(answer)
        given = []

        def start_options(payload):
            given.append((payload.agent_id, payload.status))
            return {"vault": {"current_user": payload.agent_id}, "store": InMemoryStore()}

        finished = await legion.recover_interrupted(
            [store], scan_limit=5, start_options=start_options
        )
        assert sorted(finished) == ["alice", "bob"]
        assert sorted(given) == [("alice", "running"), ("bob", "running")]
        assert sorted("'alice'" in result for result in seen) == [False, True]
        assert sorted("'bob'" in result for result in seen) == [False, True]
        for user in ("alice", "bob"):
            assert (await store.get(user)).status == "idle"

    async def test_without_start_options_a_recovered_turn_has_no_vault(self, model):
        store = InMemoryStore()
        await store.save(interrupted("alice", VaultAgent))
        seen = []

        def answer(messages):
            if messages[-1].type == "user":
                return continue_with("VaultTool.current_user()")
            seen.append(messages[-1].content)
            return reply("done")

        model.answers_with(answer)
        assert await legion.recover_interrupted([store], scan_limit=5) == ["alice"]
        assert len(seen) == 1 and "None" in seen[0]

    async def test_a_start_options_function_that_fails_skips_its_row_only(self, model, caplog):
        store = InMemoryStore()
        await store.save(interrupted("broken"))
        await store.save(interrupted("fine"))
        model.answers(reply("recovered"))

        def start_options(payload):
            if payload.agent_id == "broken":
                raise KeyError("no user for broken")
            return {}

        with caplog.at_level(logging.WARNING, logger="legion"):
            finished = await legion.recover_interrupted(
                [store], scan_limit=5, start_options=start_options
            )
        assert finished == ["fine"]
        assert "could not recover 'broken'" in caplog.text
        assert (await store.get("broken")).status == "running"
