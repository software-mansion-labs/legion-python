"""Long-lived agents: conversation state, persistence, eval, lifecycle and rate limits."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import time

import pytest

import legion
from legion import (
    Agent,
    AgentClassMismatch,
    AlreadyStarted,
    ClaimedElsewhere,
    EvalError,
    Image,
    NotRunning,
    Policy,
    RateLimit,
    RateLimited,
    RateLimitExceeded,
    Rule,
    Text,
    Tool,
    telemetry,
)
from legion.agent import class_name
from legion.messages import Message
from legion.store import ConversationState, ExecutorState, Payload
from tests.conftest import continue_with, reply, run_code
from tests.support import ClaimingStore, MathAgent, RecordingStore, VaultAgent, wait_until


class GateTool(Tool):
    """Tells the test when an evaluation is under way, then holds it there."""

    entered = None

    async def hold(self):
        GateTool.entered.set()
        await asyncio.sleep(30)


class GateAgent(Agent):
    """Agent whose evaluations can be caught mid-way."""

    tools = [GateTool]


async def hang(messages):
    await asyncio.sleep(30)


class ConversationBindingsAgent(Agent):
    """Agent with variables kept across the whole conversation."""

    config = {"binding_scope": "conversation"}


class ConfiguredAgent(Agent):
    """Test agent with custom config."""

    config = {"model": "scripted:agent-model", "max_iterations": 3}


class ReadOnlyAgent(Agent):
    """Agent that answers without running code."""

    action_types = ("return", "done")


class CustomPromptAgent(Agent):
    """Agent with custom system prompt."""

    system_prompt = "completely custom prompt"


class ScriptedLimiter:
    """A limiter that reports every call and denies by the rule's identity."""

    def __init__(self):
        self.calls = []
        self.started = set()

    async def enforce(self, agent_id, rules):
        for rule in rules:
            self.calls.append((agent_id, dict(rule.identity), rule.policy))
            verdict = rule.identity.get("verdict")
            reject = (
                verdict == "reject"
                or (verdict == "reject_after_start" and agent_id in self.started)
                or (verdict == "reject_token_limit" and rule.policy.max_tokens is not None)
            )
            if reject:
                raise RateLimitExceeded(
                    agent_id=agent_id,
                    identity=rule.identity,
                    policy=rule.policy,
                    usage={"agents": 3, "tokens": None},
                    violations=["max_agents"],
                )
        self.started.add(agent_id)


LIMIT = Policy(window_seconds=60, max_agents=2)


def limited(limiter, *identities, policy=LIMIT):
    return RateLimit(limiter=limiter, rules=[Rule(identity, policy) for identity in identities])


class TestConversation:
    async def test_messages_hold_the_history_system_prompt_first(self, model):
        model.answers(reply("Paris"))
        agent = await legion.start(MathAgent)
        assert await agent.call("What is the capital of France?") == "Paris"

        system, user, assistant = agent.messages
        assert (system.type, system.role) == ("system", "system")
        assert (user.type, user.content) == ("user", "What is the capital of France?")
        assert isinstance(user.at, int)
        assert assistant.type == "assistant"

    async def test_the_conversation_continues_across_calls(self, model):
        model.answers(reply("Paris"), reply("2 million"))
        agent = await legion.start(MathAgent)
        await agent.call("What is the capital of France?")
        await agent.call("And its population?")
        contents = [
            message.content for message in model.requests[1]["messages"] if message.type == "user"
        ]
        assert contents == ["What is the capital of France?", "And its population?"]

    async def test_options_given_at_start_override_the_agent_config(self, model):
        model.answers(reply("ok"), reply("ok"))
        agent = await legion.start(ConfiguredAgent)
        await agent.call("hi")
        assert model.requests[0]["model"] == "agent-model"
        assert agent.effective_config.max_iterations == 3

        llm_name = "scripted:call-model"
        agent = await legion.start(ConfiguredAgent, model=llm_name)
        await agent.call("hi")
        assert model.requests[1]["model"] == "call-model"

    async def test_configure_sits_between_the_defaults_and_the_agent(self, model):
        legion.configure(max_iterations=7, max_retries=9)
        agent = await legion.start(ConfiguredAgent)
        assert agent.effective_config.max_iterations == 3
        assert agent.effective_config.max_retries == 9

    async def test_cast_returns_at_once_and_runs_the_message_as_a_turn(self, model):
        release = asyncio.Event()

        async def answer(messages):
            await release.wait()
            return reply("Paris")

        model.answers(answer)
        agent = await legion.start(MathAgent)
        assert agent.cast("What is the capital of France?") is None
        await wait_until(lambda: len(model.requests) == 1)
        release.set()
        await agent.stop()
        assert [message.type for message in agent.messages] == ["system", "user", "assistant"]

    async def test_requests_are_handled_one_at_a_time_in_order(self, model):
        model.answers_with(lambda messages: reply(messages[-1].content.upper()))
        agent = await legion.start(MathAgent)
        answers = await asyncio.gather(*(agent.call(letter) for letter in "abcd"))
        assert answers == ["A", "B", "C", "D"]
        users = [message.content for message in agent.messages if message.type == "user"]
        assert users == ["a", "b", "c", "d"]

    async def test_the_system_prompt_follows_the_resolved_config(self, model):
        agent = await legion.start(MathAgent, binding_scope="conversation")
        assert "Variables also persist across turns" in agent.messages[0].content

    async def test_a_custom_system_prompt_wins(self, model):
        agent = await legion.start(CustomPromptAgent, binding_scope="conversation")
        assert agent.messages[0].content == "completely custom prompt"


class TestMessageShapes:
    async def sent(self, model, message, **options):
        model.answers(reply("ok"))
        agent = await legion.start(MathAgent, **options)
        assert await agent.call(message) == "ok"
        return next(
            message for message in model.requests[-1]["messages"] if message.type == "user"
        ).content

    async def test_parts_reach_the_model_unchanged(self, model):
        for parts in (
            [Text("Describe this image."), Image(data=b"\x01\x02\x03", media_type="image/png")],
            [Text("What is in this picture?"), Image(url="https://example.com/photo.png")],
            [Text("hello")],
        ):
            assert await self.sent(model, parts) == tuple(parts)

    async def test_a_lone_image_is_a_one_part_message(self, model):
        image = Image(url="https://example.com/photo.png")
        assert await self.sent(model, image) == (image,)

    async def test_an_image_needs_data_with_a_media_type_or_a_url(self):
        for arguments in (
            {},
            {"data": b"x"},
            {"data": b"x", "media_type": "image/png", "url": "u"},
        ):
            with pytest.raises(ValueError):
                Image(**arguments)

    async def test_anything_else_is_sent_as_its_repr(self, model):
        for value in ({"id": 1, "name": "x"}, 42, ("a", 1)):
            assert await self.sent(model, value) == repr(value)

    async def test_long_text_is_truncated(self, model):
        content = await self.sent(model, "a" * 5000, max_message_length=100)
        assert content.startswith("a" * 100)
        assert "[... truncated 4900 bytes ...]" in content
        assert await self.sent(model, "hello", max_message_length=100) == "hello"

    async def test_text_parts_are_truncated_individually_and_images_left_alone(self, model):
        image = Image(url="https://example.com/image.png")
        text, kept = await self.sent(model, [Text("a" * 5000), image], max_message_length=100)
        assert text.text.startswith("a" * 100) and "[... truncated 4900 bytes ...]" in text.text
        assert kept == image

    async def test_none_lifts_the_limit_and_the_default_is_40_000_bytes(self, model):
        big = "a" * 45_000
        assert await self.sent(model, big, max_message_length=None) == big
        content = await self.sent(model, big)
        assert content.startswith("a" * 40_000) and "[... truncated 5000 bytes ...]" in content

    async def test_a_cut_never_splits_a_character(self, model):
        for character in ("é", "€", "🙂"):
            for limit in range(40, 45):
                content = await self.sent(model, character * 100, max_message_length=limit)
                content.encode("utf-8")
                assert "[... truncated" in content


class TestConfigValidation:
    @pytest.mark.parametrize(
        ("key", "bad_values"),
        [
            ("max_message_length", [0, -1, 1.5]),
            ("idle_timeout", [0, -1, "100"]),
            ("max_bindings_bytes", [0]),
            ("sub_agent_idle_timeout", [0]),
            ("max_sub_agents", [None, -1, 1.5]),
            ("max_iterations", [0, -1, True, 2.0]),
            ("max_retries", [-1, None]),
            ("sandbox_max_memory", [0]),
            ("sandbox_max_tool_calls", [-1, 1.5, True, "10"]),
            ("tool_docs", ["ondemand"]),
            ("binding_scope", ["forever"]),
        ],
    )
    async def test_start_refuses_bad_limits(self, key, bad_values):
        for value in bad_values:
            with pytest.raises(ValueError, match=f"expected {key}"):
                await legion.start(MathAgent, **{key: value})

    async def test_good_limits_are_accepted(self):
        for options in (
            {"idle_timeout": None},
            {"idle_timeout": 50},
            {"max_sub_agents": 0},
            {"max_retries": 0},
            {"max_iterations": 1},
            {"sandbox_max_tool_calls": 0},
            {"sandbox_max_tool_calls": None},
        ):
            agent = await legion.start(MathAgent, **options)
            await agent.stop()

    async def test_a_run_whose_model_is_unreachable_leaves_nothing_behind(self):
        store = legion.InMemoryStore()
        policy = Policy(window_seconds=60, max_agents=2)
        limit = RateLimit(
            limiter=legion.InMemoryRateLimiter(store), rules=[Rule({"user": "u"}, policy)]
        )
        for _ in range(3):
            with pytest.raises(LookupError, match="no model provider named 'opneai'"):
                await legion.execute(
                    MathAgent, "hi", model="opneai:x", store=store, rate_limit=limit
                )
        assert await store.list(10) == []
        legion.configure(model="nowhere:x")
        with pytest.raises(LookupError, match="'nowhere'"):
            await legion.execute(MathAgent, "hi", store=store, rate_limit=limit)
        assert await store.list(10) == []

    async def test_a_run_sent_to_a_running_agent_uses_that_agents_model(self, model):
        store = legion.InMemoryStore()
        agent = await legion.start(MathAgent, store=store, agent_id="chat")
        legion.configure(model="nowhere:x")
        model.answers(reply("answered"))
        assert await legion.execute(MathAgent, "hi", store=store, agent_id="chat") == "answered"
        assert agent.running
        with pytest.raises(TypeError, match="unknown config keys: max_iteratons"):
            await legion.execute(MathAgent, "hi", store=store, agent_id="chat", max_iteratons=3)

    async def test_unknown_config_keys_are_refused(self):
        with pytest.raises(TypeError, match="unknown config keys: bogus"):
            await legion.start(MathAgent, bogus=True)
        with pytest.raises(TypeError, match="unknown config keys: bogus"):
            legion.configure(bogus=True)


class TestPersistence:
    async def test_each_turn_is_bracketed_by_running_and_idle(self, model):
        model.answers(reply("Paris"), reply("Berlin"))
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("What is the capital of France?")
        assert store.statuses("a") == ["running", "idle"]
        await agent.call("And of Germany?")
        assert store.statuses("a") == ["running", "idle", "running", "idle"]

    async def test_the_payloads_of_one_completed_message(self, model):
        model.answers(reply("Paris"))
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        assert await agent.call("What is the capital of France?") == "Paris"

        started, running, completed = store.writes
        assert started.agent_class == "tests.support.MathAgent"
        assert started.parent_agent_id is None and started.status is None
        assert started.conversation_state is None and started.usage == []
        assert isinstance(started.started_at, datetime.datetime)

        assert running.status == "running"
        assert [message.content for message in running.conversation_state.messages] == [
            "What is the capital of France?"
        ]
        assert running.conversation_state.bindings is None

        assert completed.status == "idle"
        assert [message.type for message in completed.conversation_state.messages] == [
            "user",
            "assistant",
        ]
        assert completed.conversation_state.executor_state is None

    async def test_the_user_message_is_saved_before_the_turn_runs(self, model):
        store = RecordingStore()
        seen = []

        async def answer(messages):
            seen.append(await store.state("a"))
            return reply("Paris")

        model.answers(answer)
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("What is the capital of France?")
        assert [message.content for message in seen[0].messages] == [
            "What is the capital of France?"
        ]

    async def test_usage_accumulates_across_turns(self, model):
        model.answers(reply("first", total_tokens=7), reply("second", total_tokens=11))
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("first turn")
        await agent.call("second turn")
        first, second = (await store.get("a")).usage
        assert (first["total_tokens"], second["total_tokens"]) == (7, 11)
        assert first["at"] <= second["at"]

    async def test_usage_entries_name_the_stored_assistant_message(self, model):
        from legion.llm import Completion

        model.answers(
            Completion(None, {"total_tokens": 5}),
            continue_with("x = 1", total_tokens=7),
            reply("first", total_tokens=11),
            reply("second", total_tokens=13),
        )
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("first turn")
        await agent.call("second turn")
        payload = await store.get("a")
        # [user, error, assistant, eval_result, assistant, user, assistant]
        assert [entry["message_index"] for entry in payload.usage] == [None, 2, 4, 6]
        for entry in payload.usage[1:]:
            assert payload.conversation_state.messages[entry["message_index"]].type == "assistant"

    async def test_a_restored_conversation_adds_only_new_usage(self, model):
        store = RecordingStore()
        await store.save(
            Payload("a", usage=[{"total_tokens": 100}], conversation_state=ConversationState())
        )
        model.answers(reply("new work", total_tokens=20))
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("continue")
        old, new = (await store.get("a")).usage
        assert old == {"total_tokens": 100}
        assert new["total_tokens"] == 20 and new["message_index"] == 1

    async def test_usage_is_left_alone_when_tracking_is_off(self, model):
        legion.configure(track_usage=False)
        store = RecordingStore()
        await store.save(
            Payload("a", usage=[{"total_tokens": 100}], conversation_state=ConversationState())
        )
        model.answers(reply("new work", total_tokens=20))
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("continue")
        assert (await store.get("a")).usage == [{"total_tokens": 100}]

    async def test_turn_scoped_variables_are_not_saved(self, model):
        model.answers(run_code("x = 42\nx"))
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        assert await agent.call("set x") == 42
        assert (await store.state("a")).bindings is None

    async def test_a_step_store_saves_a_checkpoint_per_eval(self, model):
        model.answers(continue_with("x = 42", total_tokens=7), reply("done", total_tokens=11))
        store = RecordingStore("step")
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        assert await agent.call("compute") == "done"

        _started, running, checkpoint, completed = store.writes
        assert running.status == "running"
        assert running.conversation_state.executor_state is None

        state = checkpoint.conversation_state
        assert checkpoint.status is None
        assert [message.type for message in state.messages] == ["user", "assistant", "eval_result"]
        assert state.bindings["names"] == ["x"]
        assert (state.executor_state.phase, state.executor_state.iteration) == ("awaiting_llm", 1)
        assert (
            checkpoint.usage[0]["total_tokens"] == 7 and checkpoint.usage[0]["message_index"] == 1
        )

        assert completed.status == "idle"
        assert completed.conversation_state.bindings is None
        assert completed.conversation_state.executor_state is None
        assert [entry["total_tokens"] for entry in completed.usage] == [7, 11]

    async def test_a_step_store_checkpoints_eval_and_complete_and_errors(self, model):
        model.answers(run_code("1 / 0"), run_code("1 + 1"))
        store = RecordingStore("step")
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        assert await agent.call("compute") == 2
        _started, _running, failed, completing, _completed = store.writes
        assert failed.conversation_state.messages[-1].type == "error"
        assert failed.conversation_state.executor_state.retries == 1
        assert completing.conversation_state.executor_state.phase == "completing"

    async def test_a_step_store_adds_no_checkpoint_for_a_return(self, model):
        model.answers(reply("done"))
        store = RecordingStore("step")
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("compute")
        assert len(store.writes) == 3

    async def test_conversation_scoped_variables_are_in_the_final_snapshot(self, model):
        model.answers(run_code("x = 42\nx"))
        store = RecordingStore("step")
        agent = await legion.start(ConversationBindingsAgent, store=store, agent_id="a")
        await agent.call("compute")
        _started, _running, checkpoint, completed = store.writes
        assert checkpoint.conversation_state.bindings["names"] == ["x"]
        assert completed.conversation_state.bindings["names"] == ["x"]

    async def test_iteration_scoped_variables_are_never_saved(self, model):
        model.answers(run_code("x = 42\nx"))
        store = RecordingStore("step")
        agent = await legion.start(MathAgent, store=store, agent_id="a", binding_scope="iteration")
        assert await agent.call("compute") == 42
        _started, _running, checkpoint, completed = store.writes
        assert checkpoint.conversation_state.bindings is None
        assert completed.conversation_state.bindings is None

    async def test_a_restart_restores_the_conversation_under_a_fresh_prompt(self, model):
        model.answers(reply("Paris"))
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("What is the capital of France?")
        await agent.stop()

        revived = await legion.start(MathAgent, store=store, agent_id="a", tool_docs="on_demand")
        assert [message.type for message in revived.messages] == ["system", "user", "assistant"]
        assert "Help.help(Name)" in revived.messages[0].content

    async def test_conversation_scoped_variables_survive_a_restart(self, model):
        model.answers(run_code("x = 42\nx"), run_code("x + 1"))
        store = RecordingStore()
        agent = await legion.start(ConversationBindingsAgent, store=store, agent_id="a")
        assert await agent.call("set x") == 42
        await agent.stop()
        revived = await legion.start(ConversationBindingsAgent, store=store, agent_id="a")
        assert await revived.call("use x") == 43

    async def test_an_id_is_generated_when_a_store_is_given_without_one(self, model):
        model.answers(reply("Paris"))
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store)
        assert isinstance(agent.agent_id, str) and agent.agent_id
        await agent.call("hi")
        assert await store.state(agent.agent_id) is not None

    async def test_an_agent_id_needs_a_store(self):
        with pytest.raises(ValueError, match="agent_id requires a store"):
            await legion.start(MathAgent, agent_id="a")

    async def test_a_configured_store_needs_only_an_agent_id(self, model):
        store = RecordingStore()
        legion.configure(store=store)
        model.answers(reply("Paris"))
        agent = await legion.start(MathAgent, agent_id="global-store")
        await agent.call("hi")
        assert await store.state("global-store") is not None

    async def test_agent_ids_must_be_text(self):
        store = RecordingStore()
        for agent_id in (42, b"bytes", "\udcff"):
            with pytest.raises(ValueError, match="agent_id must be a valid UTF-8 string"):
                await legion.start(MathAgent, store=store, agent_id=agent_id)
            with pytest.raises(ValueError, match="agent_id must be a valid UTF-8 string"):
                legion.lookup(agent_id)
            with pytest.raises(ValueError, match="agent_id must be a valid UTF-8 string"):
                await legion.resume(agent_id, store=store)
            with pytest.raises(ValueError, match="agent_id must be a valid UTF-8 string"):
                await legion.recover(agent_id, store=store)

    async def test_lookup_finds_a_running_agent_by_its_id(self):
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        assert legion.lookup("a") is agent
        await agent.stop()
        assert legion.lookup("a") is None
        assert legion.lookup("missing") is None

    async def test_concurrent_starts_choose_one_owner_for_an_id(self):
        store = RecordingStore()

        async def contend():
            try:
                return await legion.start(MathAgent, store=store, agent_id="a")
            except AlreadyStarted as error:
                return error

        results = await asyncio.gather(*(contend() for _ in range(8)))
        winners = [result for result in results if isinstance(result, Agent)]
        losers = [result for result in results if isinstance(result, AlreadyStarted)]
        assert len(winners) == 1 and len(losers) == 7
        assert all(loser.agent is winners[0] for loser in losers)
        assert legion.lookup("a") is winners[0]

    async def test_another_class_cannot_start_under_a_stored_conversation(self):
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.stop()
        with pytest.raises(AgentClassMismatch) as raised:
            await legion.start(VaultAgent, store=store, agent_id="a")
        assert raised.value.stored == "tests.support.MathAgent"
        assert (await store.get("a")).agent_class == "tests.support.MathAgent"
        assert legion.lookup("a") is None

    async def test_a_store_that_fails_mid_turn_stops_the_agent_and_tells_the_caller(self, model):
        model.answers(reply("Paris"))
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        store.fail_saves = True
        with pytest.raises(OSError, match="the store is down"):
            await agent.call("hi")
        assert not agent.running
        with pytest.raises(OSError):
            await agent.wait()
        store.fail_saves = False
        revived = await legion.start(MathAgent, store=store, agent_id="a")
        assert [message.type for message in revived.messages] == ["system"]


class TestBindingScope:
    async def test_a_turn_drops_its_own_variables_and_keeps_those_eval_made(self, model):
        model.answers(run_code("y = 7\ny"))
        agent = await legion.start(MathAgent)
        await agent.eval("x = 1")
        assert await agent.call("set y") == 7
        text = await agent.eval("x, 'y' in locals()")
        assert "(1, False)" in text
        assert "Available variables: `x`" in text

    async def test_a_turn_reads_the_variables_eval_made_and_cannot_change_them(self, model):
        model.answers(run_code("x = x + 1\nx"))
        agent = await legion.start(MathAgent)
        await agent.eval("x = 1")
        assert await agent.call("bump x") == 2
        text = await agent.eval("x")
        assert "```\n1\n```" in text

    async def test_variables_persist_across_turns_under_conversation_scope(self, model):
        model.answers(run_code("x = 42\nx"), run_code("x + 1"))
        agent = await legion.start(ConversationBindingsAgent)
        assert await agent.call("set x") == 42
        assert await agent.call("use x") == 43

    async def test_variables_reset_between_executions_under_iteration_scope(self, model):
        model.answers(continue_with("x = 1"), run_code("'x' in locals()"))
        agent = await legion.start(MathAgent, binding_scope="iteration")
        assert await agent.call("check") is False
        assert "Available variables" not in agent.messages[3].content


class TestEval:
    async def test_runs_code_without_a_model_and_keeps_variables(self, model):
        agent = await legion.start(MathAgent)
        await agent.eval("x = MathTool.random_add(1, 0)")
        text = await agent.eval("x + 1")
        assert "984" in text
        assert "Available variables: `x`" in text
        assert model.requests == []

    async def test_every_step_is_saved_and_never_as_running(self):
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        result = await agent.eval("1 + 1")
        with pytest.raises(EvalError) as raised:
            await agent.eval("1 +")
        error = str(raised.value)

        first_action, saved_result, second_action, saved_error = (await store.state("a")).messages
        assert json.loads(first_action.content) == {"action": "eval_and_continue", "code": "1 + 1"}
        assert (saved_result.type, saved_result.content) == ("eval_result", result)
        assert json.loads(second_action.content)["code"] == "1 +"
        assert (saved_error.type, saved_error.content) == ("error", error)
        assert store.statuses("a") == ["idle", "idle"]

    async def test_one_eval_per_call_is_recorded_in_usage(self):
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.eval("1")
        with pytest.raises(EvalError):
            await agent.eval("1 +")
        first, second = (await store.get("a")).usage
        assert (first["evals"], first["message_index"]) == (1, 0)
        assert (second["evals"], second["message_index"]) == (1, 2)
        assert "total_tokens" not in first

    async def test_code_past_the_agents_tool_call_limit_fails(self):
        agent = await legion.start(MathAgent, sandbox_max_tool_calls=2)
        assert "```\n[982, 983]\n```" in await agent.eval(
            "[MathTool.random_add(index, 0) for index in range(2)]"
        )
        with pytest.raises(
            EvalError,
            match=r"MathTool\.random_add: this execution reached its limit of 2 tool calls; narrow",
        ):
            await agent.eval("[MathTool.random_add(index, 0) for index in range(3)]")

    async def test_a_failed_eval_keeps_the_variables_as_they_were(self):
        agent = await legion.start(MathAgent)
        await agent.eval("x = 1")
        with pytest.raises(EvalError, match="ZeroDivisionError"):
            await agent.eval("x = 2\n1 / 0")
        assert "```\n1\n```" in await agent.eval("x")

    async def test_tools_read_the_vault_given_at_start(self):
        agent = await legion.start(VaultAgent, vault={"current_user": "alice"})
        assert "alice" in await agent.eval("VaultTool.current_user()")

    async def test_a_per_call_vault_holds_for_that_call_only(self):
        agent = await legion.start(VaultAgent, vault={"current_user": "owner"})
        text = await agent.eval(
            "VaultTool.token()", vault={"current_user": "alice", "token": "alice-secret"}
        )
        assert "alice-secret" in text
        text = await agent.eval("VaultTool.token()", vault={"current_user": "bob"})
        assert "alice-secret" not in text
        assert "owner" in await agent.eval("VaultTool.current_user()")

    async def test_a_rate_limited_call_runs_nothing_and_saves_nothing(self):
        store, limiter = RecordingStore(), ScriptedLimiter()
        agent = await legion.start(
            MathAgent,
            store=store,
            agent_id="a",
            rate_limit=limited(limiter, {"verdict": "reject_after_start"}),
        )
        with pytest.raises(RateLimited) as raised:
            await agent.eval("1")
        assert raised.value.violations == ["max_agents"]
        assert await store.state("a") is None

    async def test_an_agent_that_runs_no_code_refuses_before_the_rate_limit(self):
        store, limiter = RecordingStore(), ScriptedLimiter()
        agent = await legion.start(
            ReadOnlyAgent,
            store=store,
            agent_id="a",
            rate_limit=limited(limiter, {"verdict": "reject_after_start"}),
        )
        calls_at_start = len(limiter.calls)
        with pytest.raises(EvalError, match="ReadOnlyAgent runs no code"):
            await agent.eval("1")
        assert len(limiter.calls) == calls_at_start
        assert await store.state("a") is None

    async def test_a_call_whose_caller_gave_up_while_it_waited_is_skipped(self, model):
        release = asyncio.Event()

        async def answer(messages):
            await release.wait()
            return reply("done")

        model.answers(answer)
        agent = await legion.start(MathAgent)
        agent.cast("hold the agent")
        await wait_until(lambda: len(model.requests) == 1)

        abandoned = asyncio.create_task(agent.eval("abandoned = 1"))
        await asyncio.sleep(0.01)
        abandoned.cancel()
        release.set()

        assert "False" in await agent.eval("'abandoned' in locals()")
        types = [message.type for message in agent.messages]
        assert types == ["system", "user", "assistant", "assistant", "eval_result"]

    async def test_a_call_already_running_finishes_when_its_caller_gives_up(self):
        from tests.support import SlowTool

        class SlowAgent(Agent):
            """Agent whose tool can outlast its caller."""

            tools = [SlowTool]

        agent = await legion.start(SlowAgent)
        running = asyncio.create_task(agent.eval("await SlowTool.wait(0.2)\nfinished = True"))
        await asyncio.sleep(0.05)
        running.cancel()
        assert "True" in await agent.eval("finished")

    async def test_code_over_the_message_limit_or_not_utf8_is_refused_and_not_kept(self):
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a", max_message_length=10)
        with pytest.raises(EvalError, match="The code is 11 bytes, over the 10 byte limit"):
            await agent.eval("x = 1 + 111")
        with pytest.raises(EvalError, match="The code is not valid UTF-8"):
            await agent.eval("'\udcff'")
        assert await store.state("a") is None
        await agent.eval("1")

    async def test_require_agent_refuses_another_class(self):
        agent = await legion.start(MathAgent)
        with pytest.raises(
            EvalError, match="requires VaultAgent; the agent it reached is MathAgent"
        ):
            await agent.eval("1", require_agent=VaultAgent)
        await agent.eval("1", require_agent=MathAgent)

    async def test_exclude_tools_leaves_tools_out_of_that_call_only(self):
        from tests.support import MathTool

        agent = await legion.start(MathAgent)
        assert "`MathTool`" not in await agent.eval("Help.help()", exclude_tools=[MathTool])
        with pytest.raises(EvalError, match="NameError: name 'MathTool' is not defined"):
            await agent.eval("MathTool.random_add(1, 1)", exclude_tools=lambda tool: True)

        text = await agent.eval("(MathTool.random_add(1, 1), Help.help())")
        assert "983" in text and "`MathTool`" in text

        # Once an execution had the tool, its name stays bound to nothing.
        text = await agent.eval("(MathTool is None, Help.help())", exclude_tools=[MathTool])
        assert "True" in text and "`MathTool`" not in text

    async def test_a_step_that_cannot_be_saved_is_an_error_and_is_forgotten(self):
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.eval("x = 1")
        store.fail_saves = True
        with pytest.raises(EvalError, match="The code ran, but the step could not be saved"):
            await agent.eval("x = 2")
        store.fail_saves = False
        assert "```\n1\n```" in await agent.eval("x")
        # The forgotten step still counts towards max_evals.
        assert [entry["message_index"] for entry in (await store.get("a")).usage] == [0, None, 2]


class TestClaims:
    async def test_a_turn_claims_before_its_message_is_saved_and_releases_after_its_last(
        self, model
    ):
        model.answers(reply("Paris"))
        store = ClaimingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        assert store.events == ["claim", "save None", "release"]
        store.events.clear()
        assert await agent.call("capital?") == "Paris"
        assert store.events == ["claim", "save running", "save idle", "release"]
        assert store.held == {}

    async def test_a_turn_claimed_elsewhere_fails_and_appends_nothing(self, model):
        store = ClaimingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        store.elsewhere.add("a")
        writes = len(store.writes)
        with pytest.raises(ClaimedElsewhere, match="another process is running a turn"):
            await agent.call("hi")
        assert agent.running and len(store.writes) == writes
        assert [message.type for message in agent.messages] == ["system"]
        assert model.requests == []
        store.elsewhere.clear()
        model.answers(reply("ok"))
        assert await agent.call("hi") == "ok"

    async def test_a_start_claimed_elsewhere_saves_nothing_and_leaves_nothing_running(self):
        store = ClaimingStore()
        store.elsewhere.add("a")
        with pytest.raises(ClaimedElsewhere):
            await legion.start(MathAgent, store=store, agent_id="a")
        assert store.writes == [] and legion.agent._agents == {}

    async def test_evaluations_do_not_claim(self):
        store = ClaimingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        store.elsewhere.add("a")
        assert "```\n2\n```" in await agent.eval("1 + 1")

    async def test_a_start_whose_caller_gives_up_while_it_claims_leaves_no_claim(self):
        store = ClaimingStore()
        store.claim_gate = asyncio.Event()
        starting = asyncio.create_task(legion.start(MathAgent, store=store, agent_id="a"))
        await asyncio.sleep(0.01)
        starting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await starting
        store.claim_gate.set()
        await wait_until(lambda: store.events == ["claim", "release"])
        assert store.held == {} and legion.agent._agents == {}


class TestLifecycle:
    async def test_stop_waits_for_the_requests_already_sent(self, model):
        model.answers(reply("one"), reply("two"))
        agent = await legion.start(MathAgent)
        first = asyncio.create_task(agent.call("1"))
        second = asyncio.create_task(agent.call("2"))
        await asyncio.sleep(0)
        await agent.stop()
        assert (await first, await second) == ("one", "two")
        assert not agent.running

    async def test_a_stopped_agent_refuses_requests(self, model):
        agent = await legion.start(MathAgent)
        await agent.stop()
        with pytest.raises(NotRunning):
            await agent.call("hi")
        with pytest.raises(NotRunning):
            agent.cast("hi")

    async def test_cancel_stops_mid_turn_and_fails_the_waiting_callers(self, model):
        async def never(messages):
            await asyncio.sleep(30)

        model.answers(never)
        agent = await legion.start(MathAgent)
        running = asyncio.create_task(agent.call("1"))
        queued = asyncio.create_task(agent.call("2"))
        await wait_until(lambda: len(model.requests) == 1)
        agent.cancel()
        for call in (running, queued):
            with pytest.raises(NotRunning):
                await call
        await agent.wait()
        assert legion.lookup(agent.agent_id) is None

    async def test_queued_callers_learn_why_the_agent_stopped(self, model):
        model.answers(reply("Paris"))
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        store.fail_saves = True
        first = asyncio.create_task(agent.call("1"))
        second = asyncio.create_task(agent.call("2"))
        for call in (first, second):
            with pytest.raises(OSError, match="the store is down"):
                await call

    async def test_async_with_stops_the_agent(self, model):
        model.answers(reply("ok"))
        async with await legion.start(MathAgent) as agent:
            assert await agent.call("hi") == "ok"
        assert not agent.running

    async def test_started_and_stopped_are_announced(self, events):
        agent = await legion.start(MathAgent)
        await agent.stop()
        lifecycle = [(name, metadata) for name, _, metadata in events if "agent.st" in name]
        assert [name for name, _ in lifecycle] == ["legion.agent.started", "legion.agent.stopped"]
        assert all(metadata["agent"] is MathAgent for _, metadata in lifecycle)
        assert all(metadata["agent_id"] == agent.agent_id for _, metadata in lifecycle)

    async def test_idle_timeout_stops_the_agent_counted_from_the_last_request(self):
        agent = await legion.start(MathAgent, idle_timeout=0.15)
        await asyncio.sleep(0.08)
        called_at = time.monotonic()
        await agent.eval("1")
        await asyncio.wait_for(agent.wait(), 1)
        assert time.monotonic() - called_at >= 0.15
        assert legion.lookup(agent.agent_id) is None

    async def test_without_an_idle_timeout_the_agent_stays(self):
        agent = await legion.start(MathAgent)
        await asyncio.sleep(0.1)
        assert agent.running

    async def test_execute_stops_its_agent_and_persists_first(self, model, events):
        model.answers(reply("Paris"))
        store = RecordingStore()
        assert (
            await legion.execute(MathAgent, "capital?", store=store, agent_id="one-off") == "Paris"
        )
        assert [message.type for message in (await store.state("one-off")).messages] == [
            "user",
            "assistant",
        ]
        assert legion.lookup("one-off") is None
        assert events[-1][0] == "legion.agent.stopped"

    async def test_execute_sends_the_task_to_a_running_owner_of_the_id(self, model):
        model.answers(reply("first"), reply("second"))
        store = RecordingStore()
        agent = await legion.start(MathAgent, store=store, agent_id="a")
        await agent.call("one")
        assert await legion.execute(MathAgent, "two", store=store, agent_id="a") == "second"
        assert agent.running
        assert len([message for message in agent.messages if message.type == "user"]) == 2


class SlowSaveStore(legion.InMemoryStore):
    """Holds the first save that `slow` picks until `release` is set: before
    writing it, or after, as a reply slow to come back."""

    def __init__(self, slow, *, after_writing=False):
        super().__init__()
        self.slow = slow
        self.after_writing = after_writing
        self.slowed = asyncio.Event()
        self.release = asyncio.Event()

    async def save(self, payload):
        held = not self.slowed.is_set() and self.slow(payload)
        if held and self.after_writing:
            await super().save(payload)
        if held:
            self.slowed.set()
            await self.release.wait()
        if not (held and self.after_writing):
            await super().save(payload)


class TestAbandonedTurns:
    async def test_a_turn_given_up_on_keeps_the_usage_it_spent(self, model):
        store = legion.InMemoryStore()

        def answer(messages):
            if sum(1 for message in messages if message.type == "assistant") < 2:
                return continue_with("1", total_tokens=20_000)
            return hang(messages)

        model.answers_with(answer)
        run = asyncio.create_task(legion.execute(MathAgent, "hi", store=store, agent_id="chat"))
        await wait_until(lambda: len(model.requests) == 3)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        await wait_until(lambda: legion.lookup("chat") is None)
        payload = await store.get("chat")
        assert sum(entry.get("total_tokens", 0) for entry in payload.usage) == 40_000
        assert sum(entry.get("evals", 0) for entry in payload.usage) == 2
        assert [entry["message_index"] for entry in payload.usage] == [1, 3]
        types = [message.type for message in payload.conversation_state.messages]
        assert types == ["user", "assistant", "eval_result", "assistant", "eval_result", "error"]

    async def test_a_turn_cancelled_on_purpose_is_not_finished_again(self, model):
        store = legion.InMemoryStore()
        model.answers(hang)
        agent = await legion.start(MathAgent, store=store, agent_id="chat")
        agent.cast("send the email")
        await wait_until(lambda: len(model.requests) == 1)
        agent.cancel()
        await agent.wait()
        assert (await store.get("chat")).status == "idle"
        assert await legion.recover_interrupted([store], scan_limit=10) == []
        await (await legion.resume("chat", store=store)).stop()
        assert len(model.requests) == 1

    async def test_a_cancelled_turn_is_closed_so_the_next_turn_reads_that_it_was_dropped(
        self, model
    ):
        store = legion.InMemoryStore()
        model.answers(continue_with("x = 1"), hang)
        agent = await legion.start(
            MathAgent, store=store, agent_id="chat", binding_scope="conversation"
        )
        agent.cast("refund every order")
        await wait_until(lambda: len(model.requests) == 2)
        agent.cancel()
        await agent.wait()
        state = (await store.get("chat")).conversation_state
        assert [message.type for message in state.messages] == [
            "user",
            "assistant",
            "eval_result",
            "error",
        ]
        assert state.messages[-1].content == (
            "This request was cancelled before it finished. Do not continue it unless you are "
            "asked again."
        )
        assert not state.unfinished_turn and state.executor_state is None

        model.answers(reply("ok"))
        resumed = await legion.resume("chat", store=store, binding_scope="conversation")
        assert await resumed.call("what is my balance?") == "ok"
        sent = [message.type for message in model.requests[-1]["messages"][1:]]
        assert sent == ["user", "assistant", "eval_result", "error", "user"]
        assert "```\n1\n```" in await resumed.eval("x")

    async def test_a_turn_cancelled_while_its_code_ran_keeps_the_code_and_says_it_stopped(
        self, model
    ):
        GateTool.entered = asyncio.Event()
        store = legion.InMemoryStore()
        model.answers(continue_with("await GateTool.hold()", total_tokens=5))
        agent = await legion.start(GateAgent, store=store, agent_id="gate")
        agent.cast("hold the gate")
        await asyncio.wait_for(GateTool.entered.wait(), 5)
        agent.cancel()
        await agent.wait()
        payload = await store.get("gate")
        messages = payload.conversation_state.messages
        assert [message.type for message in messages] == ["user", "assistant", "error"]
        assert "GateTool.hold()" in messages[1].content
        assert messages[-1].content.startswith(
            "The code above was stopped before it finished, because the request was cancelled."
        )
        assert [(entry["message_index"], entry["total_tokens"]) for entry in payload.usage] == [
            (1, 5)
        ]

    async def test_a_cancelled_turn_stays_over_when_a_limiter_marks_the_row_running(self, model):
        GateTool.entered = asyncio.Event()
        store = legion.InMemoryStore()
        limit = RateLimit(
            limiter=legion.InMemoryRateLimiter(store),
            rules=[Rule({"user": "u1"}, Policy(window_seconds=60, max_running_agents=5))],
        )
        model.answers(hang)
        agent = await legion.start(GateAgent, store=store, agent_id="chat", rate_limit=limit)
        agent.cast("refund everything")
        await wait_until(lambda: len(model.requests) == 1)
        agent.cancel()
        await agent.wait()

        resumed = await legion.resume("chat", store=store, rate_limit=limit)
        evaluation = asyncio.create_task(resumed.eval("await GateTool.hold()"))
        await asyncio.wait_for(GateTool.entered.wait(), 5)
        assert (await store.get("chat")).status == "running"
        assert await legion.recover_interrupted([store], scan_limit=10) == []
        evaluation.cancel()
        await resumed.stop()
        assert model.requests[1:] == []

    async def test_a_turn_its_process_never_finished_is_left_for_recovery(self, model):
        store = legion.InMemoryStore()
        model.answers(hang)
        agent = await legion.start(MathAgent, store=store, agent_id="chat")
        agent.cast("send the email")
        await wait_until(lambda: len(model.requests) == 1)
        # What an event loop that shuts down does, unlike Agent.cancel().
        agent._task.cancel()
        await agent.wait()
        assert (await store.get("chat")).status == "running"

    @pytest.mark.parametrize("pattern", ["execute", "async with", "start and call"])
    async def test_a_shutdown_ends_a_turn_its_caller_owns_whichever_task_it_reaches_first(
        self, model, pattern
    ):
        store = legion.InMemoryStore()
        model.answers_with(lambda messages: hang)

        async def serve(agent_id):
            if pattern == "execute":
                await legion.execute(MathAgent, "question", store=store, agent_id=agent_id)
            elif pattern == "async with":
                async with await legion.start(MathAgent, store=store, agent_id=agent_id) as agent:
                    await agent.call("question")
            else:
                agent = await legion.start(MathAgent, store=store, agent_id=agent_id)
                await agent.call("question")

        for round_index in range(40):
            agent_id = f"chat-{round_index}"
            caller = asyncio.create_task(serve(agent_id))
            await wait_until(lambda count=round_index + 1: len(model.requests) == count)
            agent = legion.lookup(agent_id)
            assert agent is not None and agent._task is not None
            # The same pass, in both orders, as asyncio.run cancels every task at once.
            tasks = [caller, agent._task] if round_index % 2 else [agent._task, caller]
            for task in tasks:
                task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
            await agent.wait()
            await asyncio.sleep(0)
            expected = "running" if pattern == "start and call" else "idle"
            assert (await store.get(agent_id)).status == expected, round_index

    @pytest.mark.parametrize("how", ["cancel", "execute at shutdown"])
    async def test_a_turn_cut_off_for_good_in_its_opening_save_is_closed(self, model, how):
        store = SlowSaveStore(lambda payload: payload.status == "running", after_writing=True)
        model.answers(reply("refunded"))
        if how == "cancel":
            agent = await legion.start(MathAgent, store=store, agent_id="chat")
            agent.cast("refund every order")
            await store.slowed.wait()
            agent.cancel()
        else:
            caller = asyncio.create_task(
                legion.execute(MathAgent, "refund every order", store=store, agent_id="chat")
            )
            await store.slowed.wait()
            agent = legion.lookup("chat")
            assert agent is not None and agent._task is not None
            for task in (agent._task, caller):
                task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
        await agent._stopped.wait()
        payload = await store.get("chat")
        assert payload.status == "idle"
        assert [message.type for message in payload.conversation_state.messages] == [
            "user",
            "error",
        ]
        assert await legion.recover_interrupted([store], scan_limit=10) == []
        assert model.requests == []

    async def test_a_cancel_in_the_closing_save_still_saves_the_answer(self, model):
        store = SlowSaveStore(
            lambda payload: (
                payload.status == "idle" and bool(payload.conversation_state.messages)
                if payload.conversation_state is not None
                else False
            )
        )
        model.answers(reply("refunded"))
        agent = await legion.start(MathAgent, store=store, agent_id="chat")
        agent.cast("refund every order")
        await store.slowed.wait()
        agent.cancel()
        store.release.set()
        await agent._stopped.wait()
        payload = await store.get("chat")
        assert payload.status == "idle"
        assert [message.content for message in payload.conversation_state.messages][-1] == (
            json.dumps({"action": "return", "code": "", "result": "refunded"})
        )
        assert await legion.recover_interrupted([store], scan_limit=10) == []
        assert len(model.requests) == 1

    async def test_a_save_under_way_outlasts_repeated_cancels_and_a_shutdown(self, model):
        def closing(payload):
            state = payload.conversation_state
            return payload.status == "idle" and state is not None and bool(state.messages)

        store = SlowSaveStore(closing)
        model.answers(reply("refunded"), reply("refunded again"))
        agent = await legion.start(MathAgent, store=store, agent_id="chat")
        agent.cast("refund every order")
        await store.slowed.wait()
        agent.cancel()
        await asyncio.sleep(0)
        agent.cancel()
        await asyncio.sleep(0.05)
        assert agent.running
        store.release.set()
        await agent._stopped.wait()
        assert (await store.get("chat")).status == "idle"

        store.slowed.clear()
        store.release.clear()
        agent = await legion.start(MathAgent, store=store, agent_id="chat")
        agent.cast("refund every order again")
        await store.slowed.wait()
        # As asyncio.run does at its end: every task at once, the save's own too.
        for task in asyncio.all_tasks():
            if task is not asyncio.current_task():
                task.cancel()
        await agent._stopped.wait()
        payload = await store.get("chat")
        assert payload.status == "idle"
        assert payload.conversation_state.messages[-1].content == json.dumps(
            {"action": "return", "code": "", "result": "refunded again"}
        )
        assert await legion.recover_interrupted([store], scan_limit=10) == []
        assert len(model.requests) == 2

    async def test_a_shutdown_that_cancels_the_closing_save_before_it_begins_saves(self, model):
        store = legion.InMemoryStore()
        model.answers(reply("refunded"))
        test_task = asyncio.current_task()

        def cancel_every_other_task():
            for task in asyncio.all_tasks():
                if task is not test_task:
                    task.cancel()

        # Called as the turn's span ends, the closing save's task is made in the
        # same pass, so this runs before its first step, as asyncio.run's end may.
        telemetry.attach(
            "shutdown",
            ["legion.agent.message.stop"],
            lambda *event: asyncio.get_running_loop().call_soon(cancel_every_other_task),
        )
        try:
            agent = await legion.start(MathAgent, store=store, agent_id="chat")
            agent.cast("refund every order")
            await agent._stopped.wait()
        finally:
            telemetry.detach("shutdown")
        payload = await store.get("chat")
        assert payload.status == "idle"
        assert [message.type for message in payload.conversation_state.messages] == [
            "user",
            "assistant",
        ]
        assert await legion.recover_interrupted([store], scan_limit=10) == []

    async def test_a_normal_start_over_an_interrupted_turn_leaves_it_behind(self, model):
        store = legion.InMemoryStore()
        limit = RateLimit(
            limiter=legion.InMemoryRateLimiter(store),
            rules=[Rule({"user": "u1"}, Policy(window_seconds=60, max_running_agents=1))],
        )
        interrupted = ConversationState(
            (Message("user", "interrupted"),), executor_state=ExecutorState("awaiting_llm", 1, 0)
        )
        await store.save(
            Payload(
                agent_id="chat-a",
                agent_class=class_name(MathAgent),
                status="running",
                ratelimit_metadata={"user": "u1"},
                conversation_state=interrupted,
            )
        )
        chat_a = await legion.start(MathAgent, store=store, agent_id="chat-a", rate_limit=limit)
        payload = await store.get("chat-a")
        assert payload.status == "idle"
        assert payload.conversation_state.executor_state is None
        assert [message.content for message in payload.conversation_state.messages] == [
            "interrupted",
            "This request was interrupted before it finished. Do not continue it unless you are "
            "asked again.",
        ]
        assert payload.conversation_state.messages[-1].type == "error"
        model.answers(reply("ok"))
        assert await legion.execute(MathAgent, "hi", store=store, rate_limit=limit) == "ok"
        await chat_a.stop()
        assert await legion.recover_interrupted([store], scan_limit=10) == []

    async def test_an_eval_cancelled_mid_way_keeps_its_usage_and_frees_its_slot(self):
        GateTool.entered = asyncio.Event()
        store = legion.InMemoryStore()
        policy = Policy(window_seconds=60, max_running_agents=1, max_evals=10)
        limit = RateLimit(
            limiter=legion.InMemoryRateLimiter(store), rules=[Rule({"user": "u1"}, policy)]
        )
        agent = await legion.start(GateAgent, store=store, agent_id="gate", rate_limit=limit)
        evaluation = asyncio.create_task(agent.eval("await GateTool.hold()"))
        await asyncio.wait_for(GateTool.entered.wait(), 5)
        agent.cancel()
        with pytest.raises(NotRunning):
            await evaluation
        payload = await store.get("gate")
        assert payload.status == "idle"
        assert [entry["evals"] for entry in payload.usage] == [1]

    async def test_reopening_a_conversation_keeps_when_it_started(self, model):
        store = legion.InMemoryStore()
        limit = RateLimit(
            limiter=legion.InMemoryRateLimiter(store),
            rules=[Rule({"user": "u1"}, Policy(window_seconds=86400, max_agents=1))],
        )
        yesterday = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1, hours=1)
        await store.save(
            Payload(
                agent_id="chat-a",
                agent_class=class_name(MathAgent),
                status="idle",
                started_at=yesterday,
                ratelimit_metadata={"user": "u1"},
            )
        )
        chat_b = await legion.start(MathAgent, store=store, agent_id="chat-b", rate_limit=limit)
        await legion.start(MathAgent, store=store, agent_id="chat-a", rate_limit=limit)
        assert (await store.get("chat-a")).started_at == yesterday
        model.answers(reply("ok"))
        assert await chat_b.call("hi") == "ok"


class TestRateLimiting:
    async def test_a_denied_turn_is_cancelled_and_leaves_the_conversation_untouched(self, model):
        store, limiter = RecordingStore(), ScriptedLimiter()
        agent = await legion.start(
            MathAgent,
            store=store,
            agent_id="a",
            rate_limit=limited(limiter, {"verdict": "reject_after_start"}),
        )
        with pytest.raises(RateLimited) as raised:
            await agent.call("hi")
        assert raised.value.reason == "rate_limited" and raised.value.violations == ["max_agents"]
        assert model.requests == []
        assert [message.type for message in agent.messages] == ["system"]
        assert (await store.get("a")).conversation_state is None

    async def test_the_limiter_gets_every_rule_in_order(self, model):
        limiter = ScriptedLimiter()
        allowing, rejecting = {"tag": "allow"}, {"verdict": "reject_after_start"}
        agent = await legion.start(MathAgent, rate_limit=limited(limiter, allowing, rejecting))
        limiter.calls.clear()
        with pytest.raises(RateLimited):
            await agent.call("hi")
        assert [identity for _, identity, _ in limiter.calls] == [allowing, rejecting]

    async def test_a_denied_start_leaves_nothing_and_is_announced(self, model, events):
        store, limiter = RecordingStore(), ScriptedLimiter()
        options = {
            "store": store,
            "agent_id": "a",
            "rate_limit": limited(limiter, {"verdict": "reject"}),
        }
        with pytest.raises(RateLimited):
            await legion.start(MathAgent, **options)
        with pytest.raises(RateLimited):
            await legion.execute(MathAgent, "hi", **options)
        assert legion.lookup("a") is None
        assert await store.get("a") is None
        exceeded = [
            metadata for name, _, metadata in events if name == "legion.rate_limit.exceeded"
        ]
        assert exceeded[0]["agent_id"] == "a" and exceeded[0]["violations"] == ["max_agents"]
        assert not [name for name, _, _ in events if name == "legion.agent.started"]

    async def test_a_start_is_checked_against_max_agents_only(self):
        limiter = ScriptedLimiter()
        policy = Policy(
            window_seconds=60, max_agents=2, max_running_agents=1, max_tokens=100, max_evals=1
        )
        await legion.start(MathAgent, rate_limit=limited(limiter, {"tag": "x"}, policy=policy))
        [(_, _, checked)] = limiter.calls
        assert checked == Policy(window_seconds=60, max_agents=2)

        limiter.calls.clear()
        no_agent_limit = Policy(window_seconds=60, max_tokens=100)
        await legion.start(
            MathAgent, rate_limit=limited(limiter, {"tag": "x"}, policy=no_agent_limit)
        )
        assert limiter.calls == []

    async def test_an_agent_whose_tokens_are_spent_can_still_be_started(self, model):
        limiter = ScriptedLimiter()
        policy = Policy(window_seconds=60, max_agents=2, max_tokens=100)
        agent = await legion.start(
            MathAgent, rate_limit=limited(limiter, {"verdict": "reject_token_limit"}, policy=policy)
        )
        with pytest.raises(RateLimited):
            await agent.call("hi")

    async def test_the_denying_rule_is_in_the_telemetry(self, model, events):
        limiter = ScriptedLimiter()
        rejecting = {"verdict": "reject_after_start"}
        agent = await legion.start(MathAgent, rate_limit=limited(limiter, {"tag": "ok"}, rejecting))
        with pytest.raises(RateLimited):
            await agent.call("hi")
        [metadata] = [
            metadata for name, _, metadata in events if name == "legion.rate_limit.exceeded"
        ]
        assert metadata["agent"] is MathAgent and metadata["agent_id"] == agent.agent_id
        assert metadata["identity"] == rejecting and metadata["policy"] == LIMIT
        assert metadata["violations"] == ["max_agents"]

    async def test_a_limiter_without_rules_runs_unlimited_with_a_warning(self, model, caplog):
        limiter = ScriptedLimiter()
        model.answers(reply("ok"))
        with caplog.at_level(logging.WARNING, logger="legion"):
            agent = await legion.start(MathAgent, rate_limit=RateLimit(limiter=limiter))
        assert "runs without rate limiting" in caplog.text
        assert await agent.call("hi") == "ok"
        assert limiter.calls == []

    async def test_start_validates_the_rate_limit(self):
        limiter = ScriptedLimiter()
        with pytest.raises(ValueError, match="rules need a limiter"):
            await legion.start(MathAgent, rate_limit=RateLimit(rules=[Rule({"ip": "x"}, LIMIT)]))
        with pytest.raises(ValueError, match="window_seconds"):
            await legion.start(
                MathAgent, rate_limit=limited(limiter, {"ip": "x"}, policy=Policy(window_seconds=0))
            )
        with pytest.raises(ValueError, match="identity keys"):
            await legion.start(MathAgent, rate_limit=limited(limiter, {1: "x"}))
