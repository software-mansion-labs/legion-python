"""The Postgres store and rate limiter, against a development Postgres on localhost.

Uses a database of its own, `legion_python_test`, created on first use. The
connection comes from POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER and
POSTGRES_PASSWORD, defaulting to postgres:postgres@localhost:5432. Without a
reachable server every test here is skipped, and says so; with
LEGION_REQUIRE_POSTGRES=1, as in CI, they fail instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
import os
import pathlib
import sys
import threading
import time
import uuid

import asyncpg
import pytest

import legion
from legion import (
    ClaimedElsewhere,
    NotRecoverable,
    Policy,
    RateLimit,
    RateLimited,
    RateLimitExceeded,
    Rule,
)
from legion.messages import Message
from legion.postgres import (
    CURRENT_VERSION,
    PostgresRateLimiter,
    PostgresStore,
    migrate,
    migrated_version,
    migration_sql,
    rollback,
)
from legion.store import ConversationState, ExecutorState, Payload
from tests.conftest import continue_with, reply
from tests.support import MathAgent, wait_until

pytestmark = pytest.mark.postgres

DATABASE = "legion_python_test"
CONNECTION = {
    "host": os.environ.get("POSTGRES_HOST", "localhost"),
    "port": int(os.environ.get("POSTGRES_PORT", "5432")),
    "user": os.environ.get("POSTGRES_USER", "postgres"),
    "password": os.environ.get("POSTGRES_PASSWORD", "postgres"),
}
OUTSIDE_WINDOW = 120.0


@pytest.fixture(scope="session")
def database() -> str:
    async def create() -> None:
        connection = await asyncpg.connect(database="postgres", timeout=3, **CONNECTION)
        try:
            exists = await connection.fetchval(
                "SELECT 1 FROM pg_database WHERE datname = $1", DATABASE
            )
            if not exists:
                await connection.execute(f"CREATE DATABASE {DATABASE}")
        finally:
            await connection.close()

    try:
        asyncio.run(create())
    except (TimeoutError, OSError, asyncpg.PostgresError) as error:
        if os.environ.get("LEGION_REQUIRE_POSTGRES") == "1":
            raise
        pytest.skip(f"no development Postgres reachable on {CONNECTION['host']}: {error!r}")
    return DATABASE


@pytest.fixture
async def pool(database):
    pool = await asyncpg.create_pool(database=database, min_size=1, max_size=10, **CONNECTION)
    await migrate(pool)
    yield pool
    await pool.close()


@pytest.fixture
def store(pool):
    return PostgresStore(pool)


@pytest.fixture
async def table(pool):
    """A table of the test's own, so no other run's rows reach its recoveries."""
    name = f"claims_{uuid.uuid4().hex[:12]}"
    await migrate(pool, name)
    yield name
    await rollback(pool, name)


@pytest.fixture
def own_store(pool, table):
    return PostgresStore(pool, table=table)


@pytest.fixture
async def other_store(database, table):
    """The store of another process on the same table: its own pool, so its own claims."""
    pool = await asyncpg.create_pool(database=database, min_size=1, max_size=2, **CONNECTION)
    yield PostgresStore(pool, table=table)
    await pool.close()


@contextlib.contextmanager
def another_process():
    """Runs the block as another process on the same database would: with running agents of
    its own, so only Postgres keeps the two apart."""
    saved = legion.agent._agents
    legion.agent._agents = {}
    try:
        yield
    finally:
        legion.agent._agents = saved


def interrupted_row(agent_id, agent_class=MathAgent):
    return Payload(
        agent_id=agent_id,
        agent_class=legion.agent.class_name(agent_class),
        status="running",
        usage=[],
        conversation_state=ConversationState((Message("user", "charge it"),)),
    )


@pytest.fixture
def limiter(pool):
    return PostgresRateLimiter(pool)


@pytest.fixture
def identities():
    """Identities no other test or earlier run shares: the table keeps its rows."""
    unique = uuid.uuid4().hex
    ip = {"ip": f"203.0.113.42-{unique}"}
    return {
        "ip": ip,
        "other_ip": {"ip": f"198.51.100.7-{unique}"},
        "tenant_ip": {**ip, "tenant": "acme"},
        "email": {"email": f"someone-{unique}@example.com"},
    }


def new_id() -> str:
    return f"agent-{uuid.uuid4().hex}"


def policy(**limits) -> Policy:
    return Policy(**{"window_seconds": 60, **limits})


def now_milliseconds() -> int:
    return time.time_ns() // 1_000_000


def before_window() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=OUTSIDE_WINDOW)


async def insert_agent(
    pool, agent_id, identity, *, started_at=None, updated_at=None, usage=(), status="idle"
):
    import json

    now = datetime.datetime.now(datetime.UTC)
    await pool.execute(
        "INSERT INTO legion_agents (agent_id, ratelimit_metadata, started_at, usage, updated_at, status) "
        "VALUES ($1, $2::jsonb, $3, $4::jsonb[], $5, $6)",
        agent_id,
        json.dumps(identity),
        started_at or now,
        [json.dumps(entry) for entry in usage],
        updated_at or now,
        status,
    )


@contextlib.asynccontextmanager
async def listening(pool):
    """The agent ids notified on the table's channel while the block runs."""
    received: asyncio.Queue[str] = asyncio.Queue()

    def listener(_connection, _pid, _channel, payload):
        received.put_nowait(payload)

    async with pool.acquire() as connection:
        await connection.add_listener("legion_agents", listener)
        try:
            yield received
        finally:
            await connection.remove_listener("legion_agents", listener)


async def denied(limiter, agent_id, rules) -> RateLimitExceeded:
    with pytest.raises(RateLimitExceeded) as raised:
        await limiter.enforce(agent_id, rules)
    return raised.value


class TestStore:
    async def test_every_field_round_trips(self, store):
        agent_id = new_id()
        payload = Payload(
            agent_id=agent_id,
            agent_class="tests.support.MathAgent",
            parent_agent_id="parent-1",
            status="idle",
            started_at=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
            conversation_state=ConversationState(
                messages=(Message("user", "hi", at=1),),
                bindings={"state": b"\x00\xff", "names": ["x"], "tools": []},
                executor_state=ExecutorState("awaiting_llm", 2, 1),
            ),
            usage=[{"total_tokens": 100, "tool_usage": {"web_search": 1}, "at": 1_786_000_000_000}],
            ratelimit_metadata={"ip": "203.0.113.42", "tenant": "acme"},
        )
        await store.save(payload)
        assert await store.get(agent_id) == payload

    async def test_usage_is_a_jsonb_array(self, store, pool):
        agent_id = new_id()
        await store.save(Payload(agent_id, usage=[{"input_tokens": 12}, {"input_tokens": 7}]))
        kind = await pool.fetchval(
            "SELECT pg_typeof(usage)::text FROM legion_agents WHERE agent_id = $1", agent_id
        )
        assert kind == "jsonb[]"
        assert (await store.get(agent_id)).usage == [{"input_tokens": 12}, {"input_tokens": 7}]

    async def test_a_partial_insert_takes_the_column_defaults(self, store):
        agent_id = new_id()
        state = ConversationState(messages=(Message("user", "hi", at=1),))
        await store.save(Payload(agent_id, conversation_state=state))
        assert await store.get(agent_id) == Payload(
            agent_id, status="idle", usage=[], conversation_state=state
        )

    async def test_a_partial_update_keeps_the_rest_and_moves_updated_at(self, store, pool):
        agent_id = new_id()
        started_at = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
        initial = Payload(
            agent_id,
            agent_class="tests.support.MathAgent",
            parent_agent_id="parent-1",
            status="running",
            started_at=started_at,
            conversation_state=ConversationState(messages=(Message("user", "hi", at=1),)),
            usage=[{"total_tokens": 100}],
            ratelimit_metadata={"ip": "203.0.113.42"},
        )
        await store.save(initial)
        await pool.execute(
            "UPDATE legion_agents SET updated_at = $2 WHERE agent_id = $1", agent_id, started_at
        )
        await store.save(Payload(agent_id, status="idle"))

        import dataclasses

        assert await store.get(agent_id) == dataclasses.replace(initial, status="idle")
        updated_at = await pool.fetchval(
            "SELECT updated_at FROM legion_agents WHERE agent_id = $1", agent_id
        )
        assert updated_at > started_at

    async def test_missing_and_unstorable_ids(self, store):
        assert await store.get(new_id()) is None
        assert await store.get(42) is None
        with pytest.raises(TypeError):
            await store.save(Payload(42))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            await store.save({"agent_id": "user_42"})  # type: ignore[arg-type]

    async def test_list_is_newest_first(self, store):
        first, second = new_id(), new_id()
        await store.save(Payload(first))
        await store.save(Payload(second))
        await store.save(Payload(first, status="running"))
        listed = [payload.agent_id for payload in await store.list(2)]
        assert listed == [first, second]

    async def test_a_save_encodes_the_conversation_off_the_event_loop(self, store, monkeypatch):
        threads = []
        encode = ConversationState.dumps

        def dumps(state):
            threads.append(threading.current_thread())
            return encode(state)

        monkeypatch.setattr(ConversationState, "dumps", dumps)
        await store.save(Payload(new_id(), conversation_state=ConversationState()))
        assert threads and threading.main_thread() not in threads

    async def test_a_read_decodes_the_conversation_off_the_event_loop(self, own_store, monkeypatch):
        store = own_store
        agent_id = new_id()
        await store.save(Payload(agent_id, conversation_state=ConversationState()))
        threads = []
        decode = ConversationState.loads

        def loads(data):
            threads.append(threading.current_thread())
            return decode(data)

        monkeypatch.setattr(ConversationState, "loads", loads)
        assert (await store.get(agent_id)).conversation_state == ConversationState()
        assert (await store.list(1))[0].agent_id == agent_id
        assert len(threads) == 2 and threading.main_thread() not in threads

    async def test_every_save_notifies_the_tables_channel(self, store, pool):
        async with listening(pool) as received:
            agent_id = new_id()
            await store.save(Payload(agent_id, status="running"))
            while await asyncio.wait_for(received.get(), 2) != agent_id:
                pass

    async def test_an_agent_persists_and_restarts_through_postgres(self, store, model):
        agent_id = new_id()
        model.answers(continue_with("x = 41"), reply("stored"))
        agent = await legion.start(
            MathAgent, store=store, agent_id=agent_id, binding_scope="conversation"
        )
        assert await agent.call("remember") == "stored"
        await agent.stop()

        payload = await store.get(agent_id)
        assert payload.status == "idle" and payload.agent_class == "tests.support.MathAgent"
        assert [message.type for message in payload.conversation_state.messages] == [
            "user",
            "assistant",
            "eval_result",
            "assistant",
        ]
        assert payload.usage[0]["evals"] == 1

        revived = await legion.resume(agent_id, store=store, binding_scope="conversation")
        assert "42" in await revived.eval("x + 1")

    async def test_a_step_store_holds_the_checkpoint_before_the_next_request(self, pool, model):
        step_store = PostgresStore(pool, persistence_frequency="step")
        agent_id = new_id()
        seen = []

        async def first(messages):
            seen.append(await step_store.get(agent_id))
            return continue_with("x = 42")

        async def second(messages):
            seen.append(await step_store.get(agent_id))
            return reply("done")

        model.answers(first, second)
        agent = await legion.start(MathAgent, store=step_store, agent_id=agent_id)
        assert await agent.call("compute") == "done"

        before, checkpoint = seen
        assert before.status == "running"
        assert [message.type for message in before.conversation_state.messages] == ["user"]
        assert before.conversation_state.executor_state is None
        assert checkpoint.status == "running"
        assert [message.type for message in checkpoint.conversation_state.messages] == [
            "user",
            "assistant",
            "eval_result",
        ]
        assert checkpoint.conversation_state.bindings["names"] == ["x"]
        assert checkpoint.conversation_state.executor_state == ExecutorState("awaiting_llm", 1, 0)

        completed = await step_store.get(agent_id)
        assert completed.status == "idle"
        assert completed.conversation_state.bindings is None
        assert completed.conversation_state.executor_state is None


class TestJsonCodec:
    async def test_a_pool_that_decodes_json_reads_and_counts_what_the_store_wrote(
        self, database, identities
    ):
        async def init(connection):
            await connection.set_type_codec(
                "jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
            )

        pool = await asyncpg.create_pool(
            database=database, init=init, min_size=1, max_size=2, **CONNECTION
        )
        try:
            store, limiter = PostgresStore(pool), PostgresRateLimiter(pool)
            agent_id = new_id()
            rules = [Rule(identities["ip"], policy(max_tokens=1000))]
            await limiter.enforce(agent_id, rules)
            usage = [{"total_tokens": 5000, "at": now_milliseconds()}]
            await store.save(Payload(agent_id=agent_id, usage=usage))
            payload = await store.get(agent_id)
            assert payload.usage == usage and payload.ratelimit_metadata == identities["ip"]
            with pytest.raises(RateLimitExceeded):
                await limiter.enforce(agent_id, rules)
        finally:
            await pool.close()


class TestClaims:
    async def test_a_claim_is_held_against_other_processes_until_its_last_release(
        self, own_store, other_store
    ):
        agent_id = new_id()
        assert await own_store.claim(agent_id) and await own_store.claim(agent_id)
        assert not await other_store.claim(agent_id)
        await own_store.release(agent_id)
        assert not await other_store.claim(agent_id)
        await own_store.release(agent_id)
        assert own_store._claims_connection is None
        assert await other_store.claim(agent_id)
        await other_store.release(agent_id)
        await own_store.release(agent_id)
        assert await own_store.claim("bad\x00id")

    async def test_every_claim_shares_one_connection(self, own_store, pool):
        agent_ids = [new_id() for _ in range(5)]
        idle = pool.get_idle_size() + pool.get_max_size() - pool.get_size()
        assert all(await asyncio.gather(*(own_store.claim(agent_id) for agent_id in agent_ids)))
        assert pool.get_idle_size() + pool.get_max_size() - pool.get_size() == idle - 1
        await asyncio.gather(*(own_store.release(agent_id) for agent_id in agent_ids))
        assert pool.get_idle_size() + pool.get_max_size() - pool.get_size() == idle

    async def test_a_pool_without_room_for_a_save_besides_the_claims_is_refused(self, database):
        small = await asyncpg.create_pool(database=database, min_size=1, max_size=1, **CONNECTION)
        try:
            with pytest.raises(ValueError, match="at least two connections"):
                PostgresStore(small)
        finally:
            await small.close()

    async def test_claims_lost_with_their_connection_are_logged_and_the_next_takes_a_fresh_one(
        self, own_store, other_store, pool, caplog
    ):
        held, later = new_id(), new_id()
        assert await own_store.claim(held)
        backend = own_store._claims_connection.get_server_pid()
        with caplog.at_level(logging.WARNING, logger="legion"):
            await pool.execute("SELECT pg_terminate_backend($1)", backend)
            await wait_until(lambda: own_store._claims_connection is None)
        assert "lost its claims on 1 agent ids" in caplog.text
        assert await other_store.claim(held)
        await own_store.release(held)
        assert not await own_store.claim(held)
        assert await own_store.claim(later)
        await own_store.release(later)
        await other_store.release(held)

    async def test_a_connection_that_fails_its_reset_on_the_way_back_fails_no_release(
        self, database, table, other_store
    ):
        failing = False

        async def reset(connection):
            if failing:
                raise ConnectionError("the reset failed")
            await connection.reset()

        pool = await asyncpg.create_pool(
            database=database, min_size=1, max_size=3, reset=reset, **CONNECTION
        )
        try:
            store = PostgresStore(pool, table=table)
            agent_id = new_id()
            assert await store.claim(agent_id)
            failing = True
            await store.release(agent_id)
            failing = False
            assert await other_store.claim(agent_id)
            await other_store.release(agent_id)
            assert await store.claim(agent_id)
            await store.release(agent_id)
        finally:
            await pool.close()

    async def test_an_unlock_that_does_not_answer_in_time_ends_its_connection(
        self, own_store, other_store, pool, monkeypatch
    ):
        agent_id = new_id()
        assert await own_store.claim(agent_id)
        backend = own_store._claims_connection.get_server_pid()
        monkeypatch.setattr("legion.postgres._CLAIM_TIMEOUT", 1e-9)
        await own_store.release(agent_id)
        monkeypatch.undo()
        assert own_store._claims_connection is None
        for _ in range(200):
            alive = await pool.fetchval(
                "SELECT count(*) FROM pg_stat_activity WHERE pid = $1", backend
            )
            if not alive and await other_store.claim(agent_id):
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("the connection that held the lock is still open")
        await other_store.release(agent_id)

    async def test_a_turn_that_would_overlap_one_elsewhere_fails_and_saves_nothing(
        self, own_store, other_store, model
    ):
        agent_id = new_id()
        release = asyncio.Event()

        async def answer(messages):
            await release.wait()
            return reply("charged")

        model.answers_with(answer)
        here = await legion.start(MathAgent, store=own_store, agent_id=agent_id)
        with another_process():
            there = await legion.start(MathAgent, store=other_store, agent_id=agent_id)
        here.cast("charge it")
        await wait_until(lambda: len(model.requests) == 1)
        before = await own_store.get(agent_id)
        with pytest.raises(ClaimedElsewhere, match="another process is running a turn"):
            await there.call("charge it again")
        with another_process(), pytest.raises(ClaimedElsewhere):
            await legion.start(MathAgent, store=other_store, agent_id=agent_id)
        assert await own_store.get(agent_id) == before
        assert there.running and [message.type for message in there.messages] == ["system"]
        release.set()
        await here.stop()
        await there.stop()
        assert len(model.requests) == 1


class TestRecoveryAcrossProcesses:
    async def test_a_turn_another_process_has_claimed_is_left_to_it(
        self, own_store, other_store, model, caplog
    ):
        agent_id = new_id()
        await own_store.save(interrupted_row(agent_id))
        assert await other_store.claim(agent_id)
        with pytest.raises(NotRecoverable, match="another process"):
            await legion.recover(agent_id, store=own_store)
        with caplog.at_level(logging.INFO, logger="legion"):
            assert await legion.recover_interrupted([own_store], scan_limit=1) == []
        assert f"skipped recovering {agent_id!r}" in caplog.text
        await other_store.release(agent_id)
        with pytest.raises(NotRecoverable, match="no interrupted turn"):
            await legion.recover("bad\x00id", store=own_store)
        assert model.requests == []

    async def test_recovery_skips_a_turn_a_live_process_is_running(
        self, own_store, other_store, model
    ):
        agent_id = new_id()
        release = asyncio.Event()

        async def answer(messages):
            await release.wait()
            return reply("charged")

        model.answers_with(answer)
        with another_process():
            live = await legion.start(MathAgent, store=other_store, agent_id=agent_id)
        live.cast("charge it")
        await wait_until(lambda: len(model.requests) == 1)
        assert (await own_store.get(agent_id)).status == "running"
        assert await legion.recover_interrupted([own_store], scan_limit=10) == []
        release.set()
        await live.stop()
        assert len(model.requests) == 1
        assert (await own_store.get(agent_id)).status == "idle"

    async def test_resume_elsewhere_fails_while_recovery_runs(self, own_store, other_store, model):
        agent_id = new_id()
        await own_store.save(interrupted_row(agent_id))
        release = asyncio.Event()

        async def answer(messages):
            await release.wait()
            return reply("recovered")

        model.answers_with(answer)
        recovery = asyncio.create_task(legion.recover(agent_id, store=own_store))
        await wait_until(lambda: len(model.requests) == 1)
        with another_process():
            with pytest.raises(ClaimedElsewhere):
                await legion.resume(agent_id, store=other_store)
            with pytest.raises(ClaimedElsewhere):
                await legion.execute(MathAgent, "status?", store=other_store, agent_id=agent_id)
        release.set()
        await recovery
        assert len(model.requests) == 1
        messages = (await own_store.get(agent_id)).conversation_state.messages
        assert [message.type for message in messages] == ["user", "assistant"]

    async def test_cancelling_recover_keeps_the_claim_until_its_turn_has_saved(
        self, pool, table, other_store, model
    ):
        class GatedStore(PostgresStore):
            gate: asyncio.Event | None = None

            async def save(self, payload):
                if self.gate is not None:
                    await self.gate.wait()
                await super().save(payload)

        own_store = GatedStore(pool, table=table)
        agent_id = new_id()
        await own_store.save(interrupted_row(agent_id))

        async def hang(messages):
            await asyncio.sleep(30)

        model.answers(continue_with("1", total_tokens=7), hang)
        recovery = asyncio.create_task(legion.recover(agent_id, store=own_store))
        await wait_until(lambda: len(model.requests) == 2)
        own_store.gate = asyncio.Event()
        recovery.cancel()
        with pytest.raises(asyncio.CancelledError):
            await recovery
        await asyncio.sleep(0.05)
        assert not await other_store.claim(agent_id)
        own_store.gate.set()
        await wait_until(lambda: not own_store._claims)
        payload = await own_store.get(agent_id)
        assert payload.status == "running" and payload.usage[0]["total_tokens"] == 7

        model.answers(reply("recovered"))
        with another_process():
            await legion.recover(agent_id, store=other_store)
        assert (await own_store.get(agent_id)).status == "idle"

    async def test_a_pool_of_two_recovers_more_turns_at_once_than_it_has_connections(
        self, database, table, model
    ):
        small = await asyncpg.create_pool(database=database, min_size=1, max_size=2, **CONNECTION)
        own_store = PostgresStore(small, table=table)
        agent_ids = [new_id() for _ in range(3)]
        for agent_id in agent_ids:
            await own_store.save(interrupted_row(agent_id))
        together = asyncio.Event()

        async def answer(messages):
            if len(model.requests) == 3:
                together.set()
            await asyncio.wait_for(together.wait(), 5)
            return reply("recovered")

        model.answers_with(answer)
        try:
            async with asyncio.timeout(10):
                recovered = await legion.recover_interrupted(
                    [own_store], scan_limit=10, concurrency=3
                )
            assert sorted(recovered) == sorted(agent_ids)
        finally:
            await small.close()

    async def test_a_handler_holding_a_connection_opens_a_chat_recovery_is_finishing(
        self, database, table, model
    ):
        small = await asyncpg.create_pool(database=database, min_size=1, max_size=3, **CONNECTION)
        own_store = PostgresStore(small, table=table)
        agent_ids = [new_id() for _ in range(3)]
        for agent_id in agent_ids:
            await own_store.save(interrupted_row(agent_id))

        async def answer(messages):
            await asyncio.sleep(0.2)
            return reply(f"answer to {messages[-1].content}")

        model.answers_with(answer)

        async def handler():
            async with small.acquire() as connection, connection.transaction():
                await connection.execute("SELECT 1")
                agent = await legion.start(MathAgent, store=own_store, agent_id=agent_ids[0])
                answer = await agent.call("next question")
                await agent.stop()
                return answer

        try:
            async with asyncio.timeout(10):
                recovery = asyncio.create_task(
                    legion.recover_interrupted([own_store], scan_limit=10, concurrency=3)
                )
                await wait_until(lambda: len(model.requests) == 3)
                assert await handler() == "answer to next question"
                assert sorted(await recovery) == sorted(agent_ids)
        finally:
            await small.close()

    async def test_two_workers_booting_at_once_run_an_interrupted_turn_once(self, pool):
        table = f"recovery_{uuid.uuid4().hex[:12]}"
        await migrate(pool, table)
        try:
            store = PostgresStore(pool, table=table)
            await store.save(
                Payload(
                    agent_id="order-7",
                    agent_class="tests.support.ChargeAgent",
                    status="running",
                    conversation_state=ConversationState((Message("user", "charge order 7"),)),
                )
            )
            project = pathlib.Path(__file__).parent.parent
            workers = [
                await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "tests.recovery_worker",
                    table,
                    cwd=project,
                    stdout=asyncio.subprocess.PIPE,
                )
                for _ in range(2)
            ]
            outputs = [(await worker.communicate())[0].decode() for worker in workers]
            assert [worker.returncode for worker in workers] == [0, 0], outputs
            assert sum(output.count("charged\n") for output in outputs) == 1, outputs
            assert (await store.get("order-7")).status == "idle"
        finally:
            await rollback(pool, table)


class TestMigration:
    async def test_can_be_rolled_back_reapplied_and_rerun(self, pool):
        table = f"migration_{uuid.uuid4().hex[:12]}"
        assert await migrated_version(pool, table) == 0
        await migrate(pool, table)
        await migrate(pool, table)
        assert await migrated_version(pool, table) == CURRENT_VERSION
        assert await pool.fetchval(
            "SELECT to_regclass($1) IS NOT NULL", f"{table}_ratelimit_metadata_gin_idx"
        )

        await rollback(pool, table)
        await rollback(pool, table)
        assert await migrated_version(pool, table) == 0
        assert not await pool.fetchval("SELECT to_regclass($1) IS NOT NULL", table)

    async def test_a_store_on_its_own_table(self, pool):
        table = f"other_{uuid.uuid4().hex[:12]}"
        await migrate(pool, table)
        try:
            other = PostgresStore(pool, table=table)
            await other.save(Payload("a", status="running"))
            assert (await other.get("a")).status == "running"
            assert await PostgresStore(pool).get("a") is None
        finally:
            await rollback(pool, table)

    async def test_processes_migrating_at_once_all_succeed(self, database):
        table = f"migration_{uuid.uuid4().hex[:12]}"
        pools = [
            await asyncpg.create_pool(database=database, min_size=1, max_size=1, **CONNECTION)
            for _ in range(4)
        ]
        try:
            await asyncio.gather(*(migrate(each, table) for each in pools))
            assert await migrated_version(pools[0], table) == CURRENT_VERSION
        finally:
            await rollback(pools[0], table)
            for each in pools:
                await each.close()

    def test_table_names_are_checked(self):
        for name in ("agents; DROP TABLE users", "Agents", "", "1st"):
            with pytest.raises(ValueError, match="lowercase SQL identifier"):
                migration_sql(name)


class TestRateLimiter:
    async def test_allows_exactly_max_agents_and_rejects_the_next(self, limiter, identities):
        rules = [Rule(identities["ip"], policy(max_agents=2))]
        await limiter.enforce(new_id(), rules)
        await limiter.enforce(new_id(), rules)
        error = await denied(limiter, new_id(), rules)
        assert error.violations == ["max_agents"] and error.usage["agents"] == 3

    async def test_a_broader_identity_counts_more_specific_metadata(self, limiter, identities):
        await limiter.enforce(new_id(), [Rule(identities["tenant_ip"], policy(max_agents=1))])
        await denied(limiter, new_id(), [Rule(identities["ip"], policy(max_agents=1))])

    async def test_starts_before_the_window_do_not_count(self, limiter, pool, identities):
        await insert_agent(pool, new_id(), identities["ip"], started_at=before_window())
        await limiter.enforce(new_id(), [Rule(identities["ip"], policy(max_agents=1))])

    async def test_tokens_inside_the_window_count_whenever_the_agent_started(
        self, limiter, pool, identities
    ):
        usage = [{"total_tokens": 10, "at": now_milliseconds()}]
        await insert_agent(
            pool, new_id(), identities["ip"], started_at=before_window(), usage=usage
        )
        error = await denied(limiter, new_id(), [Rule(identities["ip"], policy(max_tokens=10))])
        assert error.violations == ["max_tokens"] and error.usage["tokens"] == 10

    async def test_tokens_outside_the_window_do_not_count(self, limiter, pool, identities):
        old = now_milliseconds() - int(OUTSIDE_WINDOW * 1000)
        await insert_agent(
            pool, new_id(), identities["ip"], usage=[{"total_tokens": 10, "at": old}]
        )
        await limiter.enforce(new_id(), [Rule(identities["ip"], policy(max_tokens=10))])

    async def test_rows_untouched_since_before_the_window_are_skipped(
        self, limiter, pool, identities
    ):
        usage = [{"total_tokens": 10, "at": now_milliseconds()}]
        await insert_agent(
            pool, new_id(), identities["ip"], usage=usage, updated_at=before_window()
        )
        await limiter.enforce(new_id(), [Rule(identities["ip"], policy(max_tokens=10))])

    async def test_evals_are_counted_across_rows_inside_the_window(self, limiter, pool, identities):
        now, old = now_milliseconds(), now_milliseconds() - int(OUTSIDE_WINDOW * 1000)
        ip = identities["ip"]
        await insert_agent(
            pool, new_id(), ip, usage=[{"evals": 1, "at": now}, {"evals": 1, "at": now}]
        )
        await insert_agent(pool, new_id(), ip, usage=[{"evals": 1, "at": old}])
        await insert_agent(
            pool, new_id(), identities["other_ip"], usage=[{"evals": 1, "at": now}] * 3
        )
        await limiter.enforce(new_id(), [Rule(ip, policy(max_evals=3))])
        await insert_agent(pool, new_id(), ip, usage=[{"evals": 1, "at": now}])
        error = await denied(limiter, new_id(), [Rule(ip, policy(max_evals=3))])
        assert error.violations == ["max_evals"] and error.usage["evals"] == 3

    async def test_evals_are_not_tokens(self, limiter, pool, identities):
        now = now_milliseconds()
        usage = [{"total_tokens": 10, "at": now}, {"evals": 1, "at": now}]
        await insert_agent(pool, new_id(), identities["ip"], usage=usage)
        await limiter.enforce(
            new_id(), [Rule(identities["ip"], policy(max_tokens=11, max_evals=2))]
        )

    async def test_every_violation_of_a_rule_is_reported(self, limiter, pool, identities):
        usage = [{"total_tokens": 10, "at": now_milliseconds()}]
        await insert_agent(pool, new_id(), identities["ip"], usage=usage)
        error = await denied(
            limiter, new_id(), [Rule(identities["ip"], policy(max_agents=1, max_tokens=10))]
        )
        assert set(error.violations) == {"max_agents", "max_tokens"}

    async def test_zero_limits_allow_none_and_no_limits_allow_all(self, limiter, identities):
        await denied(limiter, new_id(), [Rule(identities["ip"], policy(max_agents=0))])
        await denied(limiter, new_id(), [Rule(identities["other_ip"], policy(max_tokens=0))])
        await denied(limiter, new_id(), [Rule(identities["email"], policy(max_evals=0))])
        await limiter.enforce(new_id(), [Rule(identities["ip"], policy())])

    async def test_arguments_are_checked(self, limiter, identities):
        with pytest.raises(TypeError, match="invalid rate-limit arguments"):
            await limiter.enforce(new_id(), Rule(identities["ip"], policy()))  # type: ignore[arg-type]

    async def test_the_merged_identities_of_every_rule_are_recorded(
        self, limiter, store, identities
    ):
        agent_id = new_id()
        rules = [Rule(identities["ip"], policy()), Rule(identities["email"], policy())]
        await limiter.enforce(agent_id, rules)
        stored = await store.get(agent_id)
        assert stored.ratelimit_metadata == {**identities["ip"], **identities["email"]}
        assert stored.status == "idle"

        await store.save(Payload(agent_id, status="running"))
        assert (await store.get(agent_id)).ratelimit_metadata == stored.ratelimit_metadata

        await denied(limiter, new_id(), [Rule(identities["ip"], policy(max_agents=1))])
        await denied(limiter, new_id(), [Rule(identities["email"], policy(max_agents=1))])

    async def test_a_denied_call_records_nothing_and_names_the_first_violated_rule(
        self, limiter, pool, store, identities
    ):
        await insert_agent(pool, new_id(), {**identities["ip"], **identities["email"]})
        ip_rule = Rule(identities["ip"], policy(max_agents=1))
        email_rule = Rule(identities["email"], policy(max_agents=1))
        rejected = new_id()
        assert (await denied(limiter, rejected, [ip_rule, email_rule])).identity == identities["ip"]
        assert (await denied(limiter, rejected, [email_rule, ip_rule])).identity == identities[
            "email"
        ]
        assert await store.get(rejected) is None

    async def test_one_identity_under_several_windows(self, limiter, pool, identities):
        await insert_agent(pool, new_id(), identities["ip"], started_at=before_window())
        short, long = policy(max_agents=1), policy(window_seconds=3600, max_agents=1)
        error = await denied(
            limiter, new_id(), [Rule(identities["ip"], short), Rule(identities["ip"], long)]
        )
        assert error.policy == long

    async def test_concurrent_calls_with_overlapping_rules_in_mixed_order_admit_one(
        self, limiter, pool, identities
    ):
        ip_rule = Rule(identities["ip"], policy(max_agents=1))
        email_rule = Rule(identities["email"], policy(max_agents=1))

        async def attempt(index):
            rules = [ip_rule, email_rule] if index % 2 == 0 else [email_rule, ip_rule]
            try:
                await limiter.enforce(new_id(), rules)
            except RateLimitExceeded:
                return "exceeded"
            return "ok"

        outcomes = await asyncio.wait_for(
            asyncio.gather(*(attempt(index) for index in range(20))), 10
        )
        assert outcomes.count("ok") == 1 and outcomes.count("exceeded") == 19
        import json

        count = await pool.fetchval(
            "SELECT count(*) FROM legion_agents WHERE ratelimit_metadata @> $1::jsonb",
            json.dumps(identities["ip"]),
        )
        assert count == 1

    async def test_an_unchanged_identity_does_not_notify(self, limiter, pool, identities):
        agent_id = new_id()
        rules = [Rule(identities["ip"], policy())]
        async with listening(pool) as received:
            await limiter.enforce(agent_id, rules)
            while await asyncio.wait_for(received.get(), 2) != agent_id:
                pass
            await limiter.enforce(agent_id, rules)
            await asyncio.sleep(0.2)
            leftover = [received.get_nowait() for _ in range(received.qsize())]
            assert agent_id not in leftover

    async def test_a_new_identity_moves_the_agent_and_keeps_its_start_time(
        self, limiter, pool, identities
    ):
        agent_id = new_id()
        await limiter.enforce(agent_id, [Rule(identities["ip"], policy())])
        started = await pool.fetchval(
            "SELECT started_at FROM legion_agents WHERE agent_id = $1", agent_id
        )
        await limiter.enforce(agent_id, [Rule(identities["other_ip"], policy())])
        assert started == await pool.fetchval(
            "SELECT started_at FROM legion_agents WHERE agent_id = $1", agent_id
        )
        await limiter.enforce(new_id(), [Rule(identities["ip"], policy(max_agents=1))])
        await denied(limiter, new_id(), [Rule(identities["other_ip"], policy(max_agents=1))])


class TestRunningAgents:
    async def live_agent(self, store):
        return await legion.start(MathAgent, store=store, agent_id=new_id())

    async def test_allows_exactly_max_running_agents_live_agents(self, limiter, store, identities):
        rules = [Rule(identities["ip"], policy(max_running_agents=2))]
        first, second, third = [await self.live_agent(store) for _ in range(3)]
        await limiter.enforce(first.agent_id, rules)
        await limiter.enforce(second.agent_id, rules)
        error = await denied(limiter, third.agent_id, rules)
        assert error.violations == ["max_running_agents"] and error.usage["running"] == 3

    async def test_a_finished_turn_frees_its_slot(self, limiter, store, identities):
        rules = [Rule(identities["ip"], policy(max_running_agents=1))]
        finished = await self.live_agent(store)
        await limiter.enforce(finished.agent_id, rules)
        await store.save(Payload(finished.agent_id, status="idle"))
        await limiter.enforce((await self.live_agent(store)).agent_id, rules)

    async def test_a_running_row_whose_agent_is_gone_holds_no_slot(
        self, limiter, pool, store, identities
    ):
        await insert_agent(pool, new_id(), identities["ip"], status="running")
        rules = [Rule(identities["ip"], policy(max_running_agents=1))]
        await limiter.enforce((await self.live_agent(store)).agent_id, rules)

    async def test_a_turn_that_outlasts_the_window_keeps_its_slot(
        self, limiter, pool, store, identities
    ):
        long_turn = await self.live_agent(store)
        await pool.execute(
            "UPDATE legion_agents SET status = 'running', ratelimit_metadata = $2::jsonb, "
            "started_at = $3, updated_at = $3 WHERE agent_id = $1",
            long_turn.agent_id,
            __import__("json").dumps(identities["ip"]),
            before_window(),
        )
        rules = [Rule(identities["ip"], policy(max_running_agents=1))]
        error = await denied(limiter, (await self.live_agent(store)).agent_id, rules)
        assert error.violations == ["max_running_agents"]

    async def test_the_status_is_left_alone_without_a_running_limit(
        self, limiter, store, identities
    ):
        agent_id = new_id()
        await limiter.enforce(agent_id, [Rule(identities["ip"], policy())])
        assert (await store.get(agent_id)).status == "idle"

    async def test_concurrent_calls_admit_exactly_max_running_agents(
        self, limiter, store, identities
    ):
        rules = [Rule(identities["ip"], policy(max_running_agents=1))]
        agents = [await self.live_agent(store) for _ in range(12)]

        async def attempt(agent):
            try:
                await limiter.enforce(agent.agent_id, rules)
            except RateLimitExceeded:
                return "exceeded"
            return "ok"

        outcomes = await asyncio.wait_for(asyncio.gather(*(attempt(agent) for agent in agents)), 10)
        assert outcomes.count("ok") == 1 and outcomes.count("exceeded") == 11


class TestAgentsUnderPostgresLimits:
    async def test_usage_limits_need_a_postgres_store_on_the_limiters_table(
        self, limiter, pool, store, identities
    ):
        table = f"other_{uuid.uuid4().hex[:12]}"
        other_table_store = PostgresStore(pool, table=table)
        for limit in ("max_tokens", "max_evals", "max_running_agents"):
            limits = RateLimit(
                limiter=limiter, rules=[Rule(identities["ip"], policy(**{limit: 1}))]
            )
            for wrong in (None, legion.InMemoryStore(), other_table_store):
                with pytest.raises(
                    ValueError, match="need the agent's store to be the limiter's store"
                ):
                    await legion.start(MathAgent, store=wrong, rate_limit=limits)
        limits = RateLimit(limiter=limiter, rules=[Rule(identities["ip"], policy(max_evals=1))])
        await legion.start(MathAgent, store=store, rate_limit=limits)

    async def test_max_agents_needs_no_store(self, limiter, identities):
        limits = RateLimit(limiter=limiter, rules=[Rule(identities["ip"], policy(max_agents=1))])
        await legion.start(MathAgent, rate_limit=limits)
        with pytest.raises(RateLimited):
            await legion.start(MathAgent, rate_limit=limits)

    async def test_token_and_eval_limits_need_usage_tracking(self, limiter, store, identities):
        legion.configure(track_usage=False)
        limits = RateLimit(limiter=limiter, rules=[Rule(identities["ip"], policy(max_evals=1))])
        with pytest.raises(ValueError, match="need usage tracking"):
            await legion.start(MathAgent, store=store, rate_limit=limits)

    async def test_evals_land_in_the_store_and_count_towards_max_evals(
        self, limiter, store, identities
    ):
        agent_id = new_id()
        limits = RateLimit(limiter=limiter, rules=[Rule(identities["ip"], policy(max_evals=2))])
        agent = await legion.start(MathAgent, store=store, agent_id=agent_id, rate_limit=limits)
        first = await agent.eval("1 + 1")
        await agent.eval("2 + 2")
        with pytest.raises(RateLimited) as raised:
            await agent.eval("3 + 3")
        assert raised.value.violations == ["max_evals"]

        payload = await store.get(agent_id)
        assert payload.status == "idle" and payload.ratelimit_metadata == identities["ip"]
        assert [entry["evals"] for entry in payload.usage] == [1, 1]
        types = [message.type for message in payload.conversation_state.messages]
        assert types == ["assistant", "eval_result", "assistant", "eval_result"]
        assert payload.conversation_state.messages[1].content == first

    async def test_a_turn_holds_a_running_slot_and_frees_it(
        self, limiter, store, identities, model
    ):
        release = asyncio.Event()

        async def answer(messages):
            await release.wait()
            return reply("done")

        model.answers_with(answer)
        limits = RateLimit(
            limiter=limiter, rules=[Rule(identities["ip"], policy(max_running_agents=1))]
        )
        first = await legion.start(MathAgent, store=store, agent_id=new_id(), rate_limit=limits)
        second = await legion.start(MathAgent, store=store, agent_id=new_id(), rate_limit=limits)
        first.cast("hold the slot")
        while not model.requests:
            await asyncio.sleep(0.005)
        with pytest.raises(RateLimited) as raised:
            await second.call("no slot")
        assert raised.value.violations == ["max_running_agents"]
        release.set()
        await first.stop()
        assert await second.call("slot is free") == "done"
