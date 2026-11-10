"""Stores: partial updates, what a conversation round-trips as, and persistence frequency."""

from __future__ import annotations

import datetime

import pytest

from evoca import Image, InMemoryStore, Text
from evoca.messages import Message
from evoca.store import ConversationState, ExecutorState, Payload, persistence_frequency


class StepStore(InMemoryStore):
    persistence_frequency = "step"


class TestPersistenceFrequency:
    def test_stores_default_to_turn(self):
        class Bare:
            pass

        assert persistence_frequency(None) == "turn"
        assert persistence_frequency(Bare()) == "turn"  # type: ignore[arg-type]
        assert persistence_frequency(InMemoryStore()) == "turn"

    def test_a_store_may_declare_step(self):
        assert persistence_frequency(InMemoryStore(persistence_frequency="step")) == "step"

    def test_other_frequencies_are_refused(self):
        with pytest.raises(ValueError, match='must be "turn" or "step", got: \'often\''):
            persistence_frequency(InMemoryStore(persistence_frequency="often"))  # type: ignore[arg-type]


class TestInMemoryStore:
    async def test_none_fields_keep_what_is_stored(self):
        store = InMemoryStore()
        started_at = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
        state = ConversationState((Message("user", "hi"),), {"names": ["x"]})
        await store.save(
            Payload(
                "a",
                agent_class="app.MathAgent",
                parent_agent_id="parent-1",
                status="running",
                started_at=started_at,
                conversation_state=state,
                usage=[{"total_tokens": 100}],
                ratelimit_metadata={"ip": "203.0.113.42"},
            )
        )
        await store.save(Payload("a", status="idle"))
        stored = await store.get("a")
        assert stored == Payload(
            "a",
            agent_class="app.MathAgent",
            parent_agent_id="parent-1",
            status="idle",
            started_at=started_at,
            conversation_state=state,
            usage=[{"total_tokens": 100}],
            ratelimit_metadata={"ip": "203.0.113.42"},
        )

    async def test_missing_rows_are_none_and_lists_are_newest_first(self):
        store = InMemoryStore()
        assert await store.get("missing") is None
        assert await store.list(10) == []
        for agent_id in ("a", "b", "c"):
            await store.save(Payload(agent_id))
        await store.save(Payload("a", status="idle"))
        assert [payload.agent_id for payload in await store.list(2)] == ["a", "c"]

    async def test_only_payloads_are_saved(self):
        store = InMemoryStore()
        with pytest.raises(TypeError):
            await store.save({"agent_id": "a"})  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            await store.save(Payload(42))  # type: ignore[arg-type]


class TestConversationState:
    def test_round_trips_through_bytes(self):
        state = ConversationState(
            messages=(
                Message("user", "hi", at=1),
                Message(
                    "user", (Text("look"), Image(data=b"\x00\xff", media_type="image/png")), at=2
                ),
                Message("user", (Image(url="https://example.com/a.png"),), at=3),
                Message("assistant", '{"action": "return"}', at=4),
                Message("eval_result", "Code executed successfully.", at=5),
                Message("error", "boom", at=6),
            ),
            bindings={"state": b"\x00binary\xff", "names": ["x"], "tools": []},
            base_bindings={"state": b"base", "names": [], "tools": []},
            executor_state=ExecutorState("awaiting_llm", 2, 1),
        )
        blob = state.dumps()
        assert isinstance(blob, bytes)
        assert ConversationState.loads(blob) == state

    def test_an_empty_state_round_trips(self):
        assert ConversationState.loads(ConversationState().dumps()) == ConversationState()

    def test_an_unfinished_turn_is_a_checkpoint_or_a_trailing_user_message(self):
        user, answer = Message("user", "hi"), Message("assistant", "{}")
        assert ConversationState((user,)).unfinished_turn
        assert ConversationState(
            (user, answer), executor_state=ExecutorState("completing", 0, 0)
        ).unfinished_turn
        assert not ConversationState((user, answer)).unfinished_turn
        assert not ConversationState((answer, Message("eval_result", "ok"))).unfinished_turn
        assert not ConversationState().unfinished_turn

    def test_eval_results_and_errors_reach_the_model_in_the_user_role(self):
        roles = {
            kind: Message(kind, "x").role
            for kind in ("system", "user", "assistant", "eval_result", "error")
        }
        assert roles == {
            "system": "system",
            "user": "user",
            "assistant": "assistant",
            "eval_result": "user",
            "error": "user",
        }
