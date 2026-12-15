"""Rate limits across agents.

A rule pairs an identity, the group of agents that share a limit, with a
policy. Give an agent a limiter and rules, and every turn is checked first:

    limits = RateLimit(
        limiter=InMemoryRateLimiter(store),
        rules=[
            Rule({"ip": "203.0.113.42"}, Policy(window_seconds=60, max_agents=10)),
            Rule({"email": "someone@example.com"}, Policy(window_seconds=86400, max_agents=5)),
        ],
    )
    agent = await legion.start(ChatAgent, store=store, rate_limit=limits)

A turn runs only if every rule allows it. Rules are checked in the order
given and the first that denies is the one reported, so put the rule whose
denial you want reported first.

`legion.configure(rate_limiter=..., default_policy=...)` sets the limiter
and the policy of rules given without one, leaving only the identities to
the call site: `RateLimit(rules=[Rule({"ip": ip})])`. A limiter without rules
runs the agent unlimited and logs a warning; pass `rules=[]` to opt out on
purpose. Rules without a limiter raise.

Sub-agents inherit what their parent resolved. Each is an agent id of its
own in every group, so it counts towards `max_agents`, towards
`max_running_agents` while its turn runs - a parent waiting on it holds a
slot too - and its usage towards `max_tokens`.

Two rules may share an identity key only with the same value, since a
limiter records one membership per agent; one identity under two policies,
a per-minute and a per-day window say, is fine. An empty identity matches
every agent.

Enforcement happens when an agent starts, against `max_agents` only, and
then before every turn and every `Agent.eval`, before anything is appended
or any model is called. A denied start raises `RateLimited` and leaves
nothing behind; so does a denied turn, with the conversation untouched.
Resumed and recovered turns are not checked again: they finish work that was
already allowed. Rules are not persisted, so pass `rate_limit` to `resume`
again.

`InMemoryRateLimiter` counts within one process. `PostgresRateLimiter` in
`legion.postgres` counts across every process that shares the table, except
`max_running_agents`, which it caps per process. To keep the state
elsewhere, implement `RateLimiter.enforce`.
"""

from __future__ import annotations

import datetime
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

from .errors import RateLimitExceeded
from .store import InMemoryStore, Payload

if TYPE_CHECKING:
    from .store import Store

_logger = logging.getLogger("legion")

_LIMITS = ("max_agents", "max_running_agents", "max_tokens", "max_evals")
USAGE_LIMITS = ("max_tokens", "max_evals", "max_running_agents")


@dataclass(frozen=True, kw_only=True)
class Policy:
    """The limits of one rule, over a rolling window. `None` disables a limit.

    - `max_agents` - agent ids started during the window, sub-agents included
    - `max_running_agents` - agents mid-turn at once. It ignores the window: a
      turn holds its slot for as long as it runs. Usage is recorded when a
      turn ends, so this is what bounds how far one window can overshoot
      `max_tokens`
    - `max_tokens` - tokens recorded during the window. Checked when a turn
      starts, never during one, so one turn can carry the total past the limit
      before the next is denied
    - `max_evals` - code evaluations recorded during the window

    A limit of `0` allows none.
    """

    window_seconds: float
    max_agents: int | None = None
    max_running_agents: int | None = None
    max_tokens: int | None = None
    max_evals: int | None = None

    def validate(self) -> None:
        window = self.window_seconds
        if isinstance(window, bool) or not isinstance(window, (int, float)) or window <= 0:
            raise ValueError(f"expected window_seconds to be a positive number, got: {window!r}")
        for name in _LIMITS:
            limit = getattr(self, name)
            if limit is not None and (
                isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
            ):
                raise ValueError(
                    f"expected {name} to be a non-negative integer or None, got: {limit!r}"
                )


@dataclass(frozen=True)
class Rule:
    """One rule: the group it applies to and the limits it enforces.

    `identity` is a dict with text keys naming the group. `policy` may be
    left out where a default policy is configured.
    """

    identity: Mapping[str, Any]
    policy: Policy | None = None

    def validate(self) -> None:
        if not isinstance(self.identity, Mapping):
            raise ValueError(f"expected identity to be a dict, got: {self.identity!r}")
        bad_keys = [key for key in self.identity if not isinstance(key, str)]
        if bad_keys:
            raise ValueError(f"expected identity keys to be strings, got: {bad_keys!r}")
        if not isinstance(self.policy, Policy):
            raise ValueError(f"expected a Policy for {dict(self.identity)!r}, got: {self.policy!r}")
        self.policy.validate()


class RateLimiter(Protocol):
    async def enforce(self, agent_id: str, rules: Sequence[Rule]) -> None:
        """Allows the agent under every rule, or raises `RateLimitExceeded`.

        Rules are allowed together or denied together. An allowed agent counts
        towards each rule's limits from then on; a denied call counts for
        nothing. Raise `RateLimitExceeded` for the first rule, in order, that
        is exceeded. Any other exception fails the agent rather than letting
        it through.

        A limiter may also define `check_store(store, track_usage, rules)`,
        called when an agent starts, and raise there if it cannot count what
        the rules limit with that store.
        """
        ...


_UNSET: Any = object()


@dataclass(frozen=True)
class RateLimit:
    """The `rate_limit` option of `start`: a limiter, rules, or both.

    What is left out is inherited: from the enclosing agent for a sub-agent,
    else from `legion.configure`. Rules given here replace inherited ones
    as a whole.
    """

    limiter: RateLimiter | None = _UNSET
    rules: Sequence[Rule] = _UNSET


@dataclass(frozen=True)
class ResolvedRateLimit:
    """A limiter and complete rules, or neither when rate limiting is off."""

    limiter: RateLimiter | None = None
    rules: tuple[Rule, ...] = ()

    @property
    def active(self) -> bool:
        return self.limiter is not None and bool(self.rules)


OFF = ResolvedRateLimit()


def resolve(
    given: RateLimit | None = None, inherited: ResolvedRateLimit | None = None
) -> ResolvedRateLimit:
    """The limiter and rules to enforce for an agent about to start.

    Layers `given` over `inherited`, the enclosing agent's resolved limit
    (found automatically inside an agent), over `legion.configure`. Also
    usable by an application to rate-limit its own work under the same
    configuration: resolve, then `await resolved.limiter.enforce(id, rules)`.
    """
    from .agent import current_agent
    from .config import settings

    if given is not None and not isinstance(given, RateLimit):
        raise TypeError(f"expected rate_limit to be a RateLimit or None, got: {given!r}")
    given = given or RateLimit()

    if inherited is None:
        enclosing = current_agent()
        inherited = enclosing.rate_limit if enclosing is not None else None

    limiter = settings.rate_limiter
    rules: tuple[Rule, ...] = ()
    if inherited is not None:
        limiter, rules = inherited.limiter, inherited.rules
    if given.limiter is not _UNSET:
        limiter = given.limiter
    explicit_rules = given.rules is not _UNSET
    if explicit_rules:
        rules = _filled(given.rules, settings.default_policy)

    for rule in rules:
        rule.validate()
    _check_identities_agree(rules)

    if rules and limiter is None:
        raise ValueError(
            "rate-limit rules need a limiter - pass RateLimit(limiter=...), set "
            "legion.configure(rate_limiter=...), or drop the rules when the parent agent "
            "runs without rate limiting"
        )
    if not rules:
        if limiter is not None and not explicit_rules:
            _logger.warning(
                "%s is configured but no rules were given, so this agent runs without rate "
                "limiting; pass RateLimit(rules=[...]), or rules=[] to opt out on purpose",
                type(limiter).__name__,
            )
        return OFF
    return ResolvedRateLimit(limiter, rules)


def start_rules(rules: Sequence[Rule]) -> list[Rule]:
    """The rules an agent's start is checked against: `max_agents` alone.

    Every turn checks the other limits anyway, and a start denied on spent
    tokens would keep a crashed agent from ever being started again.
    """
    return [
        replace(
            rule,
            policy=Policy(
                window_seconds=rule.policy.window_seconds, max_agents=rule.policy.max_agents
            ),
        )
        for rule in rules
        if rule.policy is not None and rule.policy.max_agents is not None
    ]


class InMemoryRateLimiter:
    """Counts within this process, against the rows of an `InMemoryStore`.

    Pass the store your agents use: `max_tokens`, `max_evals` and
    `max_running_agents` are read from what it holds. Without one, the limiter
    keeps rows of its own and only `max_agents` is of use.
    """

    def __init__(self, store: InMemoryStore | None = None) -> None:
        self.store = store or InMemoryStore()

    async def enforce(self, agent_id: str, rules: Sequence[Rule]) -> None:
        from .agent import lookup

        now = time.time()
        rows = {row.agent_id: row for row in await self.store.list(sys.maxsize)}
        stored = rows.get(agent_id)
        metadata: dict[str, Any] = {}
        for rule in rules:
            metadata.update(rule.identity)
        mark_running = any(rule.policy.max_running_agents is not None for rule in rules)  # type: ignore[union-attr]

        update = Payload(
            agent_id=agent_id,
            ratelimit_metadata=metadata,
            started_at=None if stored and stored.started_at else _utc(now),
            status="running" if mark_running else None,
        )
        counted = {**rows, agent_id: update.merged_into(stored)}

        for rule in rules:
            policy = rule.policy
            assert policy is not None
            cutoff = now - policy.window_seconds
            members = [row for row in counted.values() if _contains(row, rule.identity)]
            usage = {
                "agents": sum(
                    1 for row in members if row.started_at and row.started_at.timestamp() >= cutoff
                )
                if policy.max_agents is not None
                else None,
                "running": sum(
                    1 for row in members if row.status == "running" and lookup(row.agent_id)
                )
                if policy.max_running_agents is not None
                else None,
                "tokens": _sum_usage(members, "total_tokens", cutoff)
                if policy.max_tokens is not None
                else None,
                "evals": _sum_usage(members, "evals", cutoff)
                if policy.max_evals is not None
                else None,
            }
            found = violations(usage, policy)
            if found:
                raise RateLimitExceeded(
                    agent_id=agent_id,
                    identity=rule.identity,
                    policy=policy,
                    usage=usage,
                    violations=found,
                )

        await self.store.save(update)

    def check_store(self, store: Store | None, track_usage: bool, rules: Sequence[Rule]) -> None:
        check_usage_limits_countable(store is self.store, store, track_usage, rules)


def violations(usage: Mapping[str, int | None], policy: Policy) -> list[str]:
    """The limits of `policy` that the measured `usage` exceeds.

    The agent and running counts include the caller's own row, so they may
    equal the limit; tokens and evals were spent before the check, so
    reaching the limit already denies.
    """
    agents, running = usage.get("agents"), usage.get("running")
    tokens, evals = usage.get("tokens"), usage.get("evals")
    checks = {
        "max_agents": agents is not None and agents > (policy.max_agents or 0),
        "max_running_agents": running is not None and running > (policy.max_running_agents or 0),
        "max_tokens": tokens is not None and tokens >= (policy.max_tokens or 0),
        "max_evals": evals is not None and evals >= (policy.max_evals or 0),
    }
    return [name for name, exceeded in checks.items() if exceeded]


def check_usage_limits_countable(
    same_store: bool, store: Any, track_usage: bool, rules: Sequence[Rule]
) -> None:
    """Raises unless a limiter can count what `rules` limit for an agent on `store`.

    Token, eval and running-agent limits are read from what the agent's store
    writes, so that store must be the limiter's; with another, or none, they
    would never deny.
    """
    limits = sorted(
        {
            name
            for rule in rules
            for name in USAGE_LIMITS
            if rule.policy is not None and getattr(rule.policy, name) is not None
        }
    )
    if not limits:
        return
    if not same_store:
        raise ValueError(
            f"rate-limit rules with {', '.join(limits)} need the agent's store to be the "
            f"limiter's store, got store: {store!r}"
        )
    if not track_usage and {"max_tokens", "max_evals"} & set(limits):
        raise ValueError(
            "rate-limit rules with max_tokens or max_evals need usage tracking, which "
            "legion.configure(track_usage=False) turns off"
        )


def _filled(rules: Any, default_policy: Policy | None) -> tuple[Rule, ...]:
    if not isinstance(rules, Sequence) or isinstance(rules, (str, bytes)):
        raise TypeError(f"expected rules to be a list, got: {rules!r}")
    filled = []
    for rule in rules:
        if not isinstance(rule, Rule):
            raise TypeError(f"expected a Rule in rules, got: {rule!r}")
        filled.append(replace(rule, policy=default_policy) if rule.policy is None else rule)
    return tuple(filled)


def _check_identities_agree(rules: Sequence[Rule]) -> None:
    seen: dict[str, Any] = {}
    for rule in rules:
        for key, value in rule.identity.items():
            if key in seen and seen[key] != value:
                raise ValueError(
                    f"rate-limit rules disagree on {key!r}: {seen[key]!r} vs {value!r}"
                )
            seen[key] = value


def _contains(row: Payload, identity: Mapping[str, Any]) -> bool:
    metadata = row.ratelimit_metadata
    if metadata is None:
        return False
    return all(key in metadata and metadata[key] == value for key, value in identity.items())


def _sum_usage(rows: Sequence[Payload], key: str, cutoff: float) -> int:
    cutoff_milliseconds = cutoff * 1000
    return sum(
        entry.get(key) or 0
        for row in rows
        for entry in row.usage or []
        if (entry.get("at") or 0) >= cutoff_milliseconds
    )


def _utc(timestamp: float) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(timestamp, datetime.UTC)
