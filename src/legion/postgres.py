"""A store and a rate limiter kept in Postgres, through an `asyncpg` pool.

    pool = await asyncpg.create_pool(dsn)
    await legion.postgres.migrate(pool)

    store = PostgresStore(pool)
    limiter = PostgresRateLimiter(pool)
    legion.configure(store=store, rate_limiter=limiter)

One table holds one row per conversation: the store writes the conversation
and its usage, the limiter its rate-limit identity, and the limiter counts
what the store wrote. They and `migrate` take a `table` name, `legion_agents`
by default; give all three the same one. Other Legion implementations default
to the same table name with other columns, so pick another `table` when one
shares the database. Needs the `postgres` extra:
`pip install "swmansion-legion[postgres]"`.

`migrate` creates the table and is safe to run on every start, from every
process at once: it applies only the schema versions the table has not seen,
and records the version in the table's comment. To run the statements
through a migration tool of your own, take them from `migration_sql`.

Several processes may share the table, but each conversation is served by
one process at a time: send every request for an `agent_id` to the same
process, as Legion keeps the running agent in memory. What it guards itself
is the turn: each turn of the model claims its `agent_id` for its process
while it runs, with a Postgres advisory lock (see `PostgresStore.claim`).
A turn that would overlap one another process is running fails with
`ClaimedElsewhere` instead of running twice, and recovery skips every turn
a live process is running, so processes recovering on boot, as in a
rolling deploy, run each interrupted turn once. The locks are held per
session, so the pool must hand out real server sessions: pgbouncer in
transaction mode does not.

The table has a trigger that sends the row's `agent_id` on the channel named
after the table on every insert or update, so a consumer can follow
conversations with `LISTEN` instead of polling.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .errors import RateLimitExceeded
from .rate_limiter import Policy, Rule, check_usage_limits_countable, violations
from .store import ConversationState, Payload, PersistenceFrequency

if TYPE_CHECKING:
    import asyncpg

_logger = logging.getLogger("legion")

DEFAULT_TABLE = "legion_agents"
# A lock or unlock answers at once from a live server, so one that takes
# longer went into a connection that died unnoticed, and every claim and
# release of the process waits behind it.
_CLAIM_TIMEOUT = 30.0
CURRENT_VERSION = 1

_COLUMNS = (
    "agent_id",
    "agent_class",
    "parent_agent_id",
    "status",
    "started_at",
    "conversation_state",
    "usage::text[] AS usage",
    "ratelimit_metadata::text AS ratelimit_metadata",
)


def migration_sql(table: str = DEFAULT_TABLE) -> list[str]:
    """The statements that bring a database without the table to the current schema."""
    table = _identifier(table)
    return [
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            agent_id text PRIMARY KEY,
            agent_class text,
            parent_agent_id text,
            status text NOT NULL DEFAULT 'idle',
            started_at timestamptz,
            conversation_state bytea,
            usage jsonb[] NOT NULL DEFAULT '{{}}',
            ratelimit_metadata jsonb,
            inserted_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS {table}_ratelimit_metadata_gin_idx
        ON {table} USING gin (ratelimit_metadata jsonb_path_ops)
        """,
        f"""
        CREATE OR REPLACE FUNCTION {table}_notify() RETURNS trigger AS $$
        BEGIN
            PERFORM pg_notify('{table}', NEW.agent_id);
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
        """,
        f"DROP TRIGGER IF EXISTS {table}_notify ON {table}",
        f"""
        CREATE TRIGGER {table}_notify AFTER INSERT OR UPDATE ON {table}
        FOR EACH ROW EXECUTE FUNCTION {table}_notify()
        """,
        f"COMMENT ON TABLE {table} IS '{CURRENT_VERSION}'",
    ]


async def migrated_version(pool: asyncpg.Pool, table: str = DEFAULT_TABLE) -> int:
    """The schema version the table is at, or 0 when it does not exist."""
    return await _version(pool, table)


async def migrate(pool: asyncpg.Pool, table: str = DEFAULT_TABLE) -> None:
    """Creates or upgrades the table. Does nothing when it is at the current version.

    Processes migrating at once take turns, and those after the first find
    the table migrated.
    """
    if await migrated_version(pool, table) >= CURRENT_VERSION:
        return
    async with pool.acquire() as connection, connection.transaction():
        await connection.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            f"legion_migrate:{_identifier(table)}",
        )
        if await _version(connection, table) >= CURRENT_VERSION:
            return
        for statement in migration_sql(table):
            await connection.execute(statement)


async def rollback(pool: asyncpg.Pool, table: str = DEFAULT_TABLE) -> None:
    """Drops the table and everything `migrate` created with it."""
    table = _identifier(table)
    async with pool.acquire() as connection, connection.transaction():
        await connection.execute(f"DROP TABLE IF EXISTS {table}")
        await connection.execute(f"DROP FUNCTION IF EXISTS {table}_notify()")


class PostgresStore:
    """An `legion.store.Store` on a Postgres table.

    `persistence_frequency="step"` also saves every step of a turn, so an
    interrupted turn can be finished later; see `legion.store`.

    A conversation is kept as a compressed blob, readable only through Legion,
    one row per conversation, upserted on every save. Usage is a `jsonb[]`
    with one element per request. The row's `status` flips to `'running'`
    when a turn starts and back to `'idle'` when it completes.

    Serve each conversation from one process at a time; see `legion.postgres`.
    The pool must hold at least two connections: one holds this process's
    claims, the others save. Share one store per pool and table, as each
    store holds a connection of its own for its claims while any are held.
    A save under way holds up its agent's stop and the event loop's shutdown
    until it ends, so give the pool a `command_timeout`, which asyncpg applies
    to every query.
    """

    def __init__(
        self,
        pool: asyncpg.Pool,
        *,
        table: str = DEFAULT_TABLE,
        persistence_frequency: PersistenceFrequency = "turn",
    ) -> None:
        if pool.get_max_size() < 2:
            raise ValueError(
                "a PostgresStore needs a pool of at least two connections: one holds the "
                f"claims of running turns, the others save; got max_size={pool.get_max_size()}"
            )
        self.pool = pool
        self.table = _identifier(table)
        self.persistence_frequency = persistence_frequency
        self._claims: dict[str, int] = {}
        self._claims_connection: Any = None
        self._claims_listener: Any = None
        self._claims_lock = asyncio.Lock()

    async def get(self, agent_id: str) -> Payload | None:
        if not _storable_id(agent_id):
            return None
        row = await self.pool.fetchrow(
            f"SELECT {', '.join(_COLUMNS)} FROM {self.table} WHERE agent_id = $1", agent_id
        )
        return await asyncio.to_thread(_payload, row) if row is not None else None

    async def list(self, limit: int) -> list[Payload]:
        rows = await self.pool.fetch(
            f"SELECT {', '.join(_COLUMNS)} FROM {self.table} ORDER BY updated_at DESC LIMIT $1",
            limit,
        )
        return await asyncio.to_thread(_payloads, rows)

    async def claim(self, agent_id: str) -> bool:
        """Claims `agent_id` for this process, and returns whether it got it:
        `False` while another process holds it. `release` gives it up.

        Legion claims an id for every turn of the model, and while a start
        decides what to do with the stored row; see `legion.postgres`. A claim
        is a session-level advisory lock on the table and the id. All of the
        store's claims share one connection of the pool, taken with the first
        and given back with the last, so they hold one connection whatever
        the number of turns under way, and they end with the process that
        holds them. An id claimed twice in this process stays claimed until
        its second release. If the connection breaks, the claims are lost:
        that is logged as a warning, and the next claim takes a fresh one.
        """
        if not _storable_id(agent_id):
            return True
        async with self._claims_lock:
            held = self._claims.get(agent_id, 0)
            if held:
                self._claims[agent_id] = held + 1
                return True
            connection = await self._connection_for_claims()
            try:
                claimed = await connection.fetchval(
                    "SELECT pg_try_advisory_lock(hashtextextended($1, 0))",
                    self._claim_key(agent_id),
                    timeout=_CLAIM_TIMEOUT,
                )
            except BaseException:
                await self._drop_claims(connection)
                raise
            if claimed:
                self._claims[agent_id] = 1
            elif not self._claims:
                await self._give_back_claims_connection()
            return bool(claimed)

    async def release(self, agent_id: str) -> None:
        """Gives up one claim on `agent_id` that `claim` took; see there."""
        async with self._claims_lock:
            held = self._claims.get(agent_id, 0)
            if held > 1:
                self._claims[agent_id] = held - 1
            if held != 1:
                return
            del self._claims[agent_id]
            connection = self._claims_connection
            try:
                await connection.execute(
                    "SELECT pg_advisory_unlock(hashtextextended($1, 0))",
                    self._claim_key(agent_id),
                    timeout=_CLAIM_TIMEOUT,
                )
            except Exception:
                await self._drop_claims(connection)
                return
            except BaseException:
                await self._drop_claims(connection)
                raise
            if not self._claims:
                await self._give_back_claims_connection()

    def _claim_key(self, agent_id: str) -> str:
        return f"{self.table}:{agent_id}"

    async def _connection_for_claims(self) -> Any:
        connection = self._claims_connection
        if connection is not None:
            return connection
        connection = await self.pool.acquire()

        def closed(_connection: Any) -> None:
            if self._claims_connection is connection:
                self._forget_claims()

        connection.add_termination_listener(closed)
        self._claims_connection, self._claims_listener = connection, closed
        return connection

    async def _give_back_claims_connection(self) -> None:
        connection, self._claims_connection = self._claims_connection, None
        if connection is not None:
            with contextlib.suppress(Exception):
                connection.remove_termination_listener(self._claims_listener)
            # A reset that fails ends the connection, which the pool replaces.
            with contextlib.suppress(Exception):
                await self.pool.release(connection)

    async def _drop_claims(self, connection: Any) -> None:
        if self._claims_connection is connection:
            self._forget_claims()
        with contextlib.suppress(Exception):
            connection.remove_termination_listener(self._claims_listener)
        # Ended rather than reset, since it may be dead or mid-query, so the
        # server frees whatever locks it still holds and the pool replaces it.
        with contextlib.suppress(Exception):
            connection.terminate()
        with contextlib.suppress(Exception):
            await self.pool.release(connection)

    def _forget_claims(self) -> None:
        if self._claims:
            _logger.warning(
                "this process lost its claims on %d agent ids in %s: the connection holding them "
                "broke. Turns under way go on, but another process may now start them too",
                len(self._claims),
                self.table,
            )
        self._claims.clear()
        self._claims_connection = None

    async def save(self, payload: Payload) -> None:
        if not isinstance(payload, Payload) or not _storable_id(payload.agent_id):
            raise TypeError(f"expected a Payload with a text agent_id, got: {payload!r}")

        state = payload.conversation_state
        values: dict[str, tuple[str, Any]] = {
            "agent_class": ("text", payload.agent_class),
            "parent_agent_id": ("text", payload.parent_agent_id),
            "status": ("text", payload.status),
            "started_at": ("timestamptz", payload.started_at),
            "conversation_state": (
                "bytea",
                await asyncio.to_thread(state.dumps) if state is not None else None,
            ),
            "usage": (
                "jsonb[]",
                None if payload.usage is None else [_json(entry) for entry in payload.usage],
            ),
            "ratelimit_metadata": (
                "jsonb",
                None if payload.ratelimit_metadata is None else _json(payload.ratelimit_metadata),
            ),
        }
        given = {name: pair for name, pair in values.items() if pair[1] is not None}
        columns = ["agent_id", *given, "updated_at"]
        placeholders = [
            "$1",
            *(f"${index}::{_cast(kind)}" for index, (kind, _) in enumerate(given.values(), 2)),
            "now()",
        ]
        updates = ", ".join(f"{name} = EXCLUDED.{name}" for name in columns[1:])
        await self.pool.execute(
            f"INSERT INTO {self.table} ({', '.join(columns)}) VALUES ({', '.join(placeholders)}) "
            f"ON CONFLICT (agent_id) DO UPDATE SET {updates}",
            payload.agent_id,
            *(value for _, value in given.values()),
        )


class PostgresRateLimiter:
    """An `legion.rate_limiter.RateLimiter` that counts across every process on the table.

    All of an agent's rules are evaluated inside one transaction: the limiter
    locks every distinct identity (in a global order, so agents naming the
    same identities in different orders cannot deadlock), records the agent,
    then checks the rules in the order given. The first violated rule raises
    and rolls the whole call back, leaving a record only of allowed calls.

    An agent's rule identities are merged into one JSON document and matched
    by containment: a rule counts the agents whose document contains its
    identity, so an agent recorded under `{"ip": ...}` and `{"email": ...}`
    counts towards both groups, and a broader identity also covers agents
    recorded with extra fields.

    `max_agents` counts rows by their start time. `max_tokens` and `max_evals`
    sum the `"total_tokens"` and `"evals"` of usage entries inside the window,
    and `max_running_agents` counts rows whose status is `running`; those
    three read what the agent's store writes, so they need that store to be
    a `PostgresStore` on this pool and table, and an agent started with them
    and any other store raises `ValueError`. Token and eval limits also need
    usage tracking.

    A running row counts only while its agent is alive in this process, so a
    turn interrupted by a crash does not hold a slot forever. Agents mid-turn
    in other processes are therefore not counted towards `max_running_agents`:
    it caps each process, not the deploy.
    """

    def __init__(self, pool: asyncpg.Pool, *, table: str = DEFAULT_TABLE) -> None:
        self.pool = pool
        self.table = _identifier(table)

    async def enforce(self, agent_id: str, rules: Sequence[Rule]) -> None:
        if not isinstance(agent_id, str) or not isinstance(rules, (list, tuple)):
            raise TypeError(f"invalid rate-limit arguments: {agent_id!r}, {rules!r}")

        metadata: dict[str, Any] = {}
        for rule in rules:
            metadata.update(rule.identity)
        policies = [_policy(rule) for rule in rules]
        mark_running = any(policy.max_running_agents is not None for policy in policies)

        async with self.pool.acquire() as connection, connection.transaction():
            # Serializes concurrent calls for one identity, so `max_agents`
            # counts every transaction in flight, not only the committed ones.
            for identity in sorted({_json(rule.identity) for rule in rules}):
                await connection.execute("SELECT pg_advisory_xact_lock(hashtext($1))", identity)

            if mark_running:
                await connection.execute(
                    f"INSERT INTO {self.table} (agent_id, ratelimit_metadata, started_at, status) "
                    "VALUES ($1, $2::text::jsonb, now(), 'running') "
                    "ON CONFLICT (agent_id) DO UPDATE "
                    "SET ratelimit_metadata = EXCLUDED.ratelimit_metadata, status = 'running'",
                    agent_id,
                    _json(metadata),
                )
            else:
                await connection.execute(
                    f"INSERT INTO {self.table} AS agent (agent_id, ratelimit_metadata, started_at) "
                    "VALUES ($1, $2::text::jsonb, now()) ON CONFLICT (agent_id) DO UPDATE "
                    "SET ratelimit_metadata = EXCLUDED.ratelimit_metadata "
                    "WHERE agent.ratelimit_metadata IS DISTINCT FROM EXCLUDED.ratelimit_metadata",
                    agent_id,
                    _json(metadata),
                )

            for rule, policy in zip(rules, policies, strict=True):
                usage = await self._usage(connection, rule.identity, policy)
                found = violations(usage, policy)
                if found:
                    raise RateLimitExceeded(
                        agent_id=agent_id,
                        identity=rule.identity,
                        policy=policy,
                        usage=usage,
                        violations=found,
                    )

    def check_store(self, store: Any, track_usage: bool, rules: Sequence[Rule]) -> None:
        same_store = (
            isinstance(store, PostgresStore)
            and store.pool is self.pool
            and store.table == self.table
        )
        check_usage_limits_countable(same_store, store, track_usage, rules)

    async def _usage(
        self, connection: Any, identity: Mapping[str, Any], policy: Policy
    ) -> dict[str, int | None]:
        from .agent import lookup

        encoded = _json(identity)
        now = time.time()
        cutoff = datetime.datetime.fromtimestamp(now - policy.window_seconds, datetime.UTC)
        usage: dict[str, int | None] = {
            "agents": None,
            "running": None,
            "tokens": None,
            "evals": None,
        }

        if policy.max_agents is not None:
            usage["agents"] = await connection.fetchval(
                f"SELECT count(*) FROM {self.table} "
                "WHERE ratelimit_metadata @> $1::text::jsonb AND started_at >= $2",
                encoded,
                cutoff,
            )
        if policy.max_running_agents is not None:
            rows = await connection.fetch(
                f"SELECT agent_id FROM {self.table} "
                "WHERE ratelimit_metadata @> $1::text::jsonb AND status = 'running'",
                encoded,
            )
            usage["running"] = sum(1 for row in rows if lookup(row["agent_id"]) is not None)

        for name, limit, key in (
            ("tokens", policy.max_tokens, "total_tokens"),
            ("evals", policy.max_evals, "evals"),
        ):
            if limit is None:
                continue
            # Usage is only ever appended by a save, and every save moves
            # updated_at, so a row untouched since before the window holds
            # nothing inside it.
            usage[name] = await connection.fetchval(
                f"SELECT coalesce(sum((entry->>$2::text)::numeric), 0)::bigint "
                f"FROM {self.table} AS agent, unnest(agent.usage) AS entry "
                "WHERE agent.ratelimit_metadata @> $1::text::jsonb "
                "AND (entry->>'at')::numeric >= $3 AND agent.updated_at >= $4",
                encoded,
                key,
                int((now - policy.window_seconds) * 1000),
                cutoff,
            )
        return usage


async def _version(database: Any, table: str) -> int:
    comment = await database.fetchval(
        "SELECT obj_description(to_regclass($1), 'pg_class')", _identifier(table)
    )
    return int(comment) if comment and comment.isdigit() else 0


def _policy(rule: Rule) -> Policy:
    if rule.policy is None:
        raise ValueError(f"the rule for {dict(rule.identity)!r} has no policy")
    return rule.policy


def _payload(row: Any) -> Payload:
    state = row["conversation_state"]
    metadata = row["ratelimit_metadata"]
    return Payload(
        agent_id=row["agent_id"],
        agent_class=row["agent_class"],
        parent_agent_id=row["parent_agent_id"],
        status=row["status"],
        started_at=row["started_at"],
        conversation_state=ConversationState.loads(state) if state is not None else None,
        usage=[json.loads(entry) for entry in row["usage"]],
        ratelimit_metadata=json.loads(metadata) if metadata is not None else None,
    )


def _payloads(rows: Sequence[Any]) -> list[Payload]:
    return [_payload(row) for row in rows]


def _cast(kind: str) -> str:
    # JSON goes over the wire as text, so a jsonb codec on the pool cannot encode it twice.
    return {"jsonb": "text::jsonb", "jsonb[]": "text[]::jsonb[]"}.get(kind, kind)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _storable_id(agent_id: Any) -> bool:
    if not isinstance(agent_id, str) or "\x00" in agent_id:
        return False
    try:
        agent_id.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _identifier(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[a-z_][a-z0-9_]{0,48}", name):
        raise ValueError(f"expected a lowercase SQL identifier for the table, got: {name!r}")
    return name
