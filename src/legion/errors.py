"""Exceptions Legion raises to application code."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agent import Agent
    from .rate_limiter import Policy


class LegionError(Exception):
    """Base class of every exception defined here."""


class Cancelled(LegionError):
    """A turn ended without an answer.

    `reason` says why in one word, the same word generated code reads when a
    sub-agent is cancelled: `"reached_max_iterations"`,
    `"reached_max_retries"` or `"rate_limited"`.
    """

    reason = "cancelled"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.reason)


class MaxIterationsReached(Cancelled):
    """The model kept evaluating code past `max_iterations` without finishing."""

    reason = "reached_max_iterations"


class MaxRetriesReached(Cancelled):
    """More than `max_retries` steps in a row failed."""

    reason = "reached_max_retries"


class RateLimited(Cancelled):
    """A rate limiter denied the start of an agent, a turn or an `eval` before it ran.

    `violations` names the limits that were reached, such as `["max_tokens"]`.
    """

    reason = "rate_limited"

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = list(violations)
        super().__init__(f"rate limited: {', '.join(self.violations)}")


class RateLimitExceeded(LegionError):
    """Raised by a `RateLimiter` for the first rule that denies a call.

    Carries the rule's `identity` and `policy`, the `usage` the limiter
    measured for it and the `violations`, the policy fields that were
    exceeded. Legion catches it and cancels the turn with `RateLimited`.
    """

    def __init__(
        self,
        *,
        agent_id: str,
        identity: Mapping[str, Any],
        policy: Policy,
        usage: Mapping[str, Any],
        violations: Sequence[str],
    ) -> None:
        self.agent_id = agent_id
        self.identity = identity
        self.policy = policy
        self.usage = usage
        self.violations = list(violations)
        super().__init__(f"rate limit exceeded for {dict(identity)!r}: {self.violations!r}")


class AlreadyStarted(LegionError):
    """A running agent already owns the agent id. `agent` is that agent."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        super().__init__(f"an agent with id {agent.agent_id!r} is already running")


class ClaimedElsewhere(LegionError):
    """Another process is running a turn of the conversation under the agent id.

    Raised by a start, a `call` or `execute` whose store claims ids across
    processes, as `legion.postgres.PostgresStore` does. Nothing was saved and
    nothing runs; `agent_id` is the id.
    """

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        super().__init__(f"another process is running a turn of this conversation ({agent_id!r})")


class AgentClassMismatch(LegionError):
    """The store holds a conversation of another agent class under the agent id.

    `stored` is the name of that class.
    """

    def __init__(self, agent_id: str, stored: str, requested: str) -> None:
        self.stored = stored
        super().__init__(f"agent id {agent_id!r} holds a conversation of {stored}, not {requested}")


class NotRunning(LegionError):
    """The agent stopped before it could take or finish the request."""


class EvalError(LegionError):
    """Code given to `Agent.eval` was refused or failed.

    The message is the text the model that wrote the code reads back.
    """


class NotResumable(LegionError):
    """The store holds no conversation with an agent class under the agent id."""


class NotRecoverable(LegionError):
    """The stored conversation is not an interrupted turn of a root agent."""
