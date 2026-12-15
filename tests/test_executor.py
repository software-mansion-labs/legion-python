"""The model's loop for one turn: actions, retries, usage and checkpoints."""

from __future__ import annotations

import json

import pytest

import legion
from legion import (
    Agent,
    InMemoryStore,
    MaxIterationsReached,
    MaxRetriesReached,
    _schema,
    executor,
    llm,
)
from legion.guard import ALLOW, Deny
from legion.llm import Completion
from legion.messages import Message
from tests.conftest import continue_with, reply, run_code
from tests.support import MathAgent


class NoArithmetic:
    def check(self, code, context):
        return Deny("addition is off limits here") if "+" in code else ALLOW


class ReturnOnlyAgent(Agent):
    """An agent restricted to return/done actions only."""

    action_types = ("return", "done")


class StructuredOutputAgent(Agent):
    """An agent with a custom output schema."""

    output_schema = {
        "type": "object",
        "properties": {"summary": {"type": "string"}, "score": {"type": "integer"}},
        "required": ["summary", "score"],
    }


class DeeplyNestedAgent(Agent):
    """An agent with deeply nested output schema."""

    output_schema = {
        "type": "object",
        "properties": {
            "data": {"type": "object", "properties": {"name": {"type": "string"}}},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "meta": {"type": "object", "properties": {"tag": {"type": "string"}}},
                    },
                },
            },
        },
    }


async def run_turn(agent_class, task, checkpoint=None, **options):
    """Runs the executor directly, the way an agent does for one turn."""
    agent = await legion.start(agent_class, **options)
    messages = [Message("system", "system"), Message("user", task)]
    return await executor.run(agent, messages, None, None, checkpoint)


class TestActions:
    async def test_return_gives_the_result(self, model):
        model.answers(reply("42"))
        assert await legion.execute(MathAgent, "what is 42?") == "42"

    async def test_done_gives_none(self, model):
        model.answers({"action": "done", "code": "", "result": ""})
        assert await legion.execute(MathAgent, "nothing") is None

    async def test_eval_and_complete_runs_code_and_returns_its_value(self, model):
        model.answers(run_code("1 + 1"))
        assert await legion.execute(MathAgent, "add") == 2

    async def test_eval_and_continue_chains_into_the_next_iteration(self, model):
        model.answers(continue_with("x = 10"), run_code("x * 2"))
        assert await legion.execute(MathAgent, "compute") == 20

    async def test_the_model_is_told_the_result_and_the_variables(self, model):
        model.answers(
            continue_with("total = MathTool.random_add(1, 2)\nprint('added')"),
            run_code("total + 1"),
        )
        assert await legion.execute(MathAgent, "add") == 984

        fed_back = model.requests[1]["messages"][-1]
        assert fed_back.type == "eval_result"
        assert fed_back.role == "user"
        assert fed_back.content.startswith("Code executed successfully. Result:\n```\nNone\n```\n")
        assert "Output:\n```\nadded\n```" in fed_back.content
        assert "Available variables: `total`" in fed_back.content

    async def test_cancels_after_max_iterations(self, model):
        model.answers_with(lambda messages: continue_with("1"))
        with pytest.raises(MaxIterationsReached) as raised:
            await legion.execute(MathAgent, "loop forever")
        assert raised.value.reason == "reached_max_iterations"
        assert len(model.requests) == 10

    async def test_retries_failing_code_and_cancels_after_max_retries(self, model):
        model.answers_with(lambda messages: run_code("raise ValueError('boom')"))
        with pytest.raises(MaxRetriesReached):
            await legion.execute(MathAgent, "fail")
        assert len(model.requests) == 4

        told = model.requests[1]["messages"][-1]
        assert told.type == "error"
        assert told.content.startswith("Code execution failed:\n\n")
        assert "ValueError: boom" in told.content
        assert told.content.endswith("Please fix the error and try again.")

    async def test_a_guard_denial_stops_the_code_and_reaches_the_model(self, model):
        model.answers(run_code("1 + 1"), run_code("21 * 2"))
        assert await legion.execute(MathAgent, "add things", eval_guard=NoArithmetic()) == 42
        told = model.requests[1]["messages"][-1].content
        assert "refused by NoArithmetic: addition is off limits here" in told

    @pytest.mark.parametrize(
        ("failure", "expected_tokens"),
        [
            (ConnectionError("connection refused"), [11]),
            (lambda messages: (_ for _ in ()).throw(RuntimeError("provider exploded")), [11]),
            (Completion({"code": "1 + 1", "result": ""}, {"total_tokens": 7}), [7, 11]),
            (Completion(None, {"total_tokens": 7}), [7, 11]),
        ],
    )
    async def test_a_failed_or_malformed_response_is_retried(self, model, failure, expected_tokens):
        model.answers(failure, reply("recovered", total_tokens=11))
        turn = await run_turn(MathAgent, "recover")
        assert turn.value == "recovered"
        assert [entry["total_tokens"] for entry in turn.usage] == expected_tokens

    async def test_a_model_request_that_outlasts_llm_timeout_is_a_failed_step(self, model):
        import asyncio

        async def never(messages):
            await asyncio.sleep(30)

        model.answers(never, reply("recovered"))
        assert await legion.execute(MathAgent, "wait", llm_timeout=0.05) == "recovered"
        assert "LLM request failed: TimeoutError" in model.requests[1]["messages"][-1].content

    async def test_a_disallowed_action_is_retried_without_running_its_code(self, model):
        model.answers(run_code("MathTool.random_add(1, 1)"), reply("answer"))
        assert await legion.execute(ReturnOnlyAgent, "do something") == "answer"
        told = model.requests[1]["messages"][-1].content
        assert "Action 'eval_and_complete' is not allowed for ReturnOnlyAgent" in told

    async def test_an_eval_action_without_code_is_an_error(self, model):
        model.answers({"action": "eval_and_complete", "code": "", "result": ""}, reply("ok"))
        assert await legion.execute(MathAgent, "nothing to run") == "ok"
        assert "Unexpected action" in model.requests[1]["messages"][-1].content

    async def test_code_that_is_not_valid_python_is_fed_back(self, model):
        model.answers(run_code("return 1 +"), reply("fixed"))
        assert await legion.execute(MathAgent, "add") == "fixed"
        assert "SyntaxError" in model.requests[1]["messages"][-1].content


class TestConfigurationErrors:
    async def test_an_unknown_provider_fails_the_call_and_leaves_no_trace(self):
        store = InMemoryStore()
        agent = await legion.start(MathAgent, model="opneai:gpt-4o", store=store)
        with pytest.raises(LookupError, match="no model provider named 'opneai'"):
            await agent.call("hi")
        assert agent.running and [message.type for message in agent.messages] == ["system"]
        saved = await store.get(agent.agent_id)
        assert saved is None or saved.conversation_state is None

    async def test_a_model_string_without_a_provider_fails_at_once(self):
        with pytest.raises(ValueError, match="provider:model"):
            await legion.execute(MathAgent, "hi", model="gpt-4o")

    async def test_a_provider_without_credentials_fails_at_once(self, monkeypatch):
        pytest.importorskip("openai")
        for name in ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY", "OPENAI_BASE_URL"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.delitem(llm._providers, "openai", raising=False)
        with pytest.raises(Exception, match="api_key") as raised:
            await legion.execute(MathAgent, "hi", model="openai:gpt-4o")
        assert not isinstance(raised.value, MaxRetriesReached)

    async def test_a_resumed_turn_checks_the_model_before_its_first_request(self):
        agent = await legion.start(MathAgent, model="opneai:gpt-4o")
        messages = [Message("system", "system"), Message("user", "hi")]
        with pytest.raises(LookupError):
            await executor.run(agent, messages, None, None, None)

    async def test_running_out_of_retries_names_the_last_failed_request(self, model):
        model.answers(RuntimeError("Error code: 401 - invalid api key"))
        with pytest.raises(MaxRetriesReached) as raised:
            await legion.execute(MathAgent, "hi", max_retries=0)
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert "401" in str(raised.value.__cause__)


class TestUsage:
    async def test_usage_is_text_keyed_recursively_and_timestamped(self, model):
        import time

        usage = {"input_tokens": 12, "output_tokens": 5, "tool_usage": {"web_search": 1}}
        model.answers(Completion({"action": "return", "code": "", "result": "42"}, usage))
        before = time.time_ns() // 1_000_000
        turn = await run_turn(MathAgent, "what is 42?")
        [entry] = turn.usage
        assert entry["input_tokens"] == 12
        assert entry["tool_usage"] == {"web_search": 1}
        assert before <= entry["at"] <= time.time_ns() // 1_000_000

    async def test_the_request_whose_action_ran_code_is_flagged_as_one_eval(self, model):
        model.answers(continue_with("x = 10", total_tokens=7), reply("done", total_tokens=11))
        turn = await run_turn(MathAgent, "compute")
        eval_request, return_request = turn.usage
        assert eval_request["total_tokens"] == 7 and eval_request["evals"] == 1
        assert return_request["total_tokens"] == 11 and "evals" not in return_request

    async def test_a_failed_evaluation_counts_as_one_eval(self, model):
        model.answers(run_code("1 / 0", total_tokens=7), reply("recovered", total_tokens=11))
        turn = await run_turn(MathAgent, "fail once")
        assert turn.usage[0]["evals"] == 1
        assert "evals" not in turn.usage[1]

    async def test_each_entry_names_the_message_its_request_produced(self, model):
        model.answers(Completion(None, {"total_tokens": 7}), reply("done", total_tokens=11))
        turn = await run_turn(MathAgent, "compute")
        # [system, user], then the error prompt fills 2 and the retry's answer lands at 3.
        assert [entry["message_index"] for entry in turn.usage] == [None, 3]
        assert turn.messages[3].type == "assistant"

    async def test_an_entry_names_no_message_when_retries_run_out(self, model):
        model.answers(Completion(None, {"total_tokens": 7}))
        turn = await run_turn(MathAgent, "compute", max_retries=0)
        assert isinstance(turn.cancelled, MaxRetriesReached)
        assert [entry["message_index"] for entry in turn.usage] == [None]
        assert [message.type for message in turn.messages] == ["system", "user"]

    async def test_llm_request_telemetry_carries_the_usage(self, model, events):
        model.answers(Completion(None, {"total_tokens": 7}), reply("recovered", total_tokens=11))
        await run_turn(MathAgent, "recover")
        stops = [metadata for name, _, metadata in events if name == "legion.llm.request.stop"]
        assert stops[0]["usage"]["message_index"] is None and "error" in stops[0]
        assert stops[1]["object"]["action"] == "return"
        assert stops[1]["usage"]["message_index"] == stops[1]["message_count"]


class TestCheckpoints:
    async def test_continuing_and_completing_results_are_checkpointed(self, model):
        model.answers(continue_with("x = 10"), run_code("x * 2"))
        seen = []

        async def checkpoint(messages, bindings, state, usage):
            seen.append((list(messages), bindings, state, list(usage)))

        turn = await run_turn(MathAgent, "compute", checkpoint)
        assert turn.value == 20
        (
            (first_messages, first_bindings, first_state, first_usage),
            (second_messages, _, second_state, _),
        ) = seen
        assert first_messages[-1].type == "eval_result"
        assert first_bindings["names"] == ["x"]
        assert (first_state.phase, first_state.iteration, first_state.retries) == (
            "awaiting_llm",
            1,
            0,
        )
        assert len(first_usage) == 1
        assert second_messages[-1].type == "eval_result"
        assert (second_state.phase, second_state.iteration) == ("completing", 1)

    async def test_a_recoverable_error_checkpoints_the_current_counters(self, model):
        model.answers(run_code("1 / 0"), reply("recovered"))
        seen = []

        async def checkpoint(messages, bindings, state, usage):
            seen.append((messages[-1].type, bindings, state))

        await run_turn(MathAgent, "recover", checkpoint)
        [(last_type, bindings, state)] = seen
        assert last_type == "error" and bindings is None
        assert (state.phase, state.iteration, state.retries) == ("awaiting_llm", 0, 1)

    async def test_a_return_is_not_checkpointed(self, model):
        model.answers(reply("done"))
        seen = []

        async def checkpoint(*arguments):
            seen.append(arguments)

        await run_turn(MathAgent, "finish", checkpoint)
        assert seen == []

    async def test_a_failing_checkpoint_stops_the_turn_before_the_next_request(self, model):
        model.answers_with(lambda messages: continue_with("1 + 1"))

        async def checkpoint(*arguments):
            raise OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            await run_turn(MathAgent, "compute", checkpoint)
        assert len(model.requests) == 1

    async def test_a_completing_checkpoint_finishes_without_a_request(self, model):
        from legion.store import ExecutorState

        agent = await legion.start(MathAgent)
        messages = [Message("system", "system"), Message("user", "compute")]
        turn = await executor.run(agent, messages, None, ExecutorState("completing", 1, 0))
        assert turn.value is None and turn.cancelled is None
        assert model.requests == []


class TestMessageLength:
    async def test_results_and_errors_fed_back_are_truncated(self, model):
        model.answers(
            continue_with("'a' * 5000"), run_code("raise ValueError('x' * 5000)"), reply("done")
        )
        turn = await run_turn(MathAgent, "generate a lot", max_message_length=200)
        feedback = [
            message for message in turn.messages if message.type in ("eval_result", "error")
        ]
        assert [message.type for message in feedback] == ["eval_result", "error"]
        assert "[... cut at 200 bytes; the value is larger ...]" in feedback[0].content
        assert "[... truncated" in feedback[1].content
        for message in feedback:
            assert len(message.content) < 1000


class TriageAgent(Agent):
    """Triages a ticket."""

    output_schema = {
        "type": "object",
        "properties": {"priority": {"type": "string", "enum": ["low", "high"]}},
        "required": ["priority"],
    }


class TestSchema:
    async def test_a_code_result_that_does_not_match_the_schema_is_retried(self, model):
        model.answers(run_code("tickets = [3, 1]\nlen(tickets)"), run_code("{'priority': 'high'}"))
        assert await legion.execute(TriageAgent, "triage #7") == {"priority": "high"}
        told = model.requests[1]["messages"][-1]
        assert told.type == "error"
        assert told.content == (
            "The result does not match the output schema: the result should be object, got 2. "
            "Finish with one that does."
        )

    async def test_a_code_result_that_never_matches_runs_out_of_retries(self, model):
        model.answers_with(lambda messages: run_code("{'priority': 'urgent'}"))
        with pytest.raises(MaxRetriesReached):
            await legion.execute(TriageAgent, "triage #7", max_retries=1)
        told = model.requests[1]["messages"][-1]
        assert "result['priority'] should be one of ['low', 'high'], got 'urgent'" in told.content

    async def test_a_returned_result_the_provider_did_not_hold_to_the_schema_is_retried(
        self, model
    ):
        model.answers(reply({"priority": 3}), reply({"priority": "low"}))
        assert await legion.execute(TriageAgent, "triage #7") == {"priority": "low"}
        assert len(model.requests) == 2
        told = model.requests[1]["messages"][-1]
        assert told.type == "error" and told.content.startswith(
            "The result does not match the output schema: result['priority'] should be"
        )
        assert "Code execution failed" not in told.content

    async def test_a_plain_text_agent_returns_the_code_value_as_it_is(self, model):
        model.answers(run_code("[1, 2]"))
        assert await legion.execute(MathAgent, "list") == [1, 2]

    def test_the_schema_check_follows_json_schema(self):
        assert (
            _schema.mismatch(True, {"type": "integer"}) == "the result should be integer, got True"
        )
        assert _schema.mismatch(1, {"type": ["string", "null"]}) is not None
        assert _schema.mismatch(None, {"type": ["string", "null"]}) is None
        assert _schema.mismatch(1.5, {"type": "number"}) is None
        assert _schema.mismatch(True, {"enum": [1]}) is not None
        assert _schema.mismatch({}, {"type": "object", "required": ["id"]}) == (
            "the result is missing 'id'"
        )
        closed = {"type": "object", "properties": {}, "additionalProperties": False}
        assert (
            _schema.mismatch({"extra": 1}, closed)
            == "the result has 'extra', which the schema does not allow"
        )
        assert _schema.mismatch({"extra": 1}, {"type": "object", "properties": {}}) is None
        patterned = {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "patternProperties": {"^x-": {"type": "string"}},
            "additionalProperties": False,
        }
        assert _schema.mismatch({"id": 1, "x-trace": "abc"}, patterned) is None
        assert _schema.mismatch({"id": "one", "x-trace": "abc"}, patterned) == (
            "result['id'] should be integer, got 'one'"
        )
        nested = {
            "type": "array",
            "items": {"type": "object", "properties": {"id": {"type": "integer"}}},
        }
        assert _schema.mismatch([{"id": 1}, {"id": "2"}], nested) == (
            "result[1]['id'] should be integer, got '2'"
        )
        either = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
        assert _schema.mismatch(3, either) is None
        assert (
            _schema.mismatch([], either)
            == "the result should match one of the anyOf schemas, got []"
        )
        defined = {
            "$defs": {"tag": {"type": "string"}},
            "type": "array",
            "items": {"$ref": "#/$defs/tag"},
        }
        assert _schema.mismatch(["a", 2], defined) == "result[1] should be string, got 2"
        assert _schema.mismatch("x", {"const": "x"}) is None

    async def test_a_structured_result_passes_through(self, model):
        model.answers(reply({"summary": "all good", "score": 95}))
        assert await legion.execute(StructuredOutputAgent, "evaluate") == {
            "summary": "all good",
            "score": 95,
        }

    async def test_eval_and_complete_returns_the_code_value_not_the_result_field(self, model):
        model.answers(run_code('{"summary": "computed", "score": 42}'))
        assert await legion.execute(StructuredOutputAgent, "compute") == {
            "summary": "computed",
            "score": 42,
        }

    async def test_the_schema_names_the_language_and_the_allowed_actions(self, model):
        model.answers(reply("ok"))
        await legion.execute(ReturnOnlyAgent, "hi")
        schema = model.requests[0]["schema"]
        assert schema["required"] == ["action", "code", "result"]
        assert schema["additionalProperties"] is False
        assert schema["properties"]["action"]["enum"] == ["return", "done"]
        assert "Python code to execute" in schema["properties"]["code"]["description"]
        assert "plain text shown to the user" in schema["properties"]["action"]["description"]

    async def test_nested_objects_are_closed_for_strict_output(self, model):
        model.answers(reply({"data": {"name": "x"}, "items": []}))
        await legion.execute(DeeplyNestedAgent, "test")
        result = model.requests[0]["schema"]["properties"]["result"]
        assert result["additionalProperties"] is False
        assert result["properties"]["data"]["additionalProperties"] is False
        item = result["properties"]["items"]["items"]
        assert item["additionalProperties"] is False
        assert item["properties"]["meta"]["additionalProperties"] is False
        assert "additionalProperties" not in DeeplyNestedAgent.output_schema

    async def test_the_assistant_message_is_the_action_as_json(self, model):
        model.answers(reply("42"))
        agent = await legion.start(MathAgent)
        await agent.call("what?")
        assert json.loads(agent.messages[-1].content) == {
            "action": "return",
            "code": "",
            "result": "42",
        }
