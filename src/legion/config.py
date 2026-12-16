"""Agent configuration and the process-wide settings it is layered on."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from .sandbox import DEFAULT_MAX_MEMORY, DEFAULT_MAX_TOOL_CALLS, PythonSandbox, Sandbox

if TYPE_CHECKING:
    from .guard import EvalGuard
    from .rate_limiter import Policy, RateLimiter
    from .store import Store

DEFAULT_MODEL = "openai:gpt-5.6-luna"
_PYTHON_SANDBOX = PythonSandbox()


@dataclass(frozen=True, kw_only=True)
class Config:
    """How an agent runs. Durations are seconds; `None` lifts a limit.

    An agent's effective config is these defaults, overridden by
    `legion.configure(...)`, then by the agent class's `config`, then by the
    keyword arguments given to `start` or `execute`.
    """

    model: str = DEFAULT_MODEL
    """A `provider:model` string, resolved by `legion.llm`."""

    max_iterations: int = 10
    """Code executions the model may make in one turn before it is cancelled. At least 1."""

    max_retries: int = 3
    """Failed steps in a row, a bad response or code that raised, before the turn is cancelled."""

    llm_timeout: float | None = 300.0
    """How long one model request may take. A request that runs out counts as a failed step."""

    sandbox: Sandbox = _PYTHON_SANDBOX
    """Evaluates the code the agent writes; see `legion.sandbox`."""

    sandbox_timeout: float | None = 60.0
    """How long one code execution may take, tool calls included, before it is stopped."""

    sandbox_max_memory: int | None = DEFAULT_MAX_MEMORY
    """Bytes the code of one execution may allocate before it is stopped."""

    sandbox_max_tool_calls: int | None = DEFAULT_MAX_TOOL_CALLS
    """Tool calls the code of one execution may make. The call past them raises
    in the code without reaching the tool, and so does every call after it."""

    eval_guard: EvalGuard | None = None
    """Vets generated code before it runs; see `legion.guard`."""

    binding_scope: Literal["iteration", "turn", "conversation"] = "turn"
    """How long the variables of generated code live: one execution, one turn, or
    the whole conversation. Variables made by `Agent.eval`, outside any turn,
    outlive turns under `"turn"`."""

    max_message_length: int | None = 40_000
    """Bytes of text one message may add to the conversation: user input, an
    execution's result or an error. Longer text is cut and marked. Code given
    to `Agent.eval` is refused rather than cut."""

    max_bindings_bytes: int | None = 10_000_000
    """Size of the variables an execution may leave behind. One that would exceed
    it fails and the previous variables stand."""

    idle_timeout: float | None = None
    """Seconds without a request after which the agent stops."""

    max_sub_agents: int = 10
    """Sub-agents `AgentTool` may run at once for one agent: one-off calls,
    `parallel` tasks and long-lived ones from `start` together."""

    sub_agent_idle_timeout: float | None = 1800.0
    """The `idle_timeout` given to sub-agents started by `AgentTool.start`."""

    tool_docs: Literal["inline", "on_demand"] | None = None
    """How the system prompt documents tools: `"inline"` embeds every tool's
    description, `"on_demand"` lists them by summary and leaves the rest to the
    `Help` tool. `None` means inline for an agent the application drives and
    on demand over MCP, where hosts cap the instructions."""


_FIELDS = {field.name for field in dataclasses.fields(Config)}
_POSITIVE_OR_NONE = (
    "idle_timeout",
    "max_bindings_bytes",
    "max_message_length",
    "sub_agent_idle_timeout",
    "sandbox_timeout",
    "llm_timeout",
)


@dataclass
class Settings:
    """Process-wide defaults, set with `legion.configure`."""

    config: dict[str, Any] = dataclasses.field(default_factory=dict)
    store: Store | None = None
    track_usage: bool = True
    rate_limiter: RateLimiter | None = None
    default_policy: Policy | None = None
    max_concurrent_evaluations: int | None = None
    max_evaluations_per_principal: int | None = None


settings = Settings()

_UNSET: Any = object()


def configure(
    *,
    store: Store | None = _UNSET,
    track_usage: bool = _UNSET,
    rate_limiter: RateLimiter | None = _UNSET,
    default_policy: Policy | None = _UNSET,
    max_concurrent_evaluations: int | None = _UNSET,
    max_evaluations_per_principal: int | None = _UNSET,
    **config: Any,
) -> None:
    """Sets defaults for every agent started afterwards in this process.

    Keyword arguments named after `Config` fields become the defaults agents
    resolve their config from. The rest apply to every agent as they are:

    - `store` - persists every agent's conversation; see `legion.store`
    - `track_usage` - whether token and evaluation usage is recorded (default `True`)
    - `rate_limiter`, `default_policy` - the limiter rules are enforced by, and
      the policy of rules given without one; see `legion.rate_limiter`
    - `max_concurrent_evaluations` - evaluations the process runs at once
      (default: one per CPU), and `max_evaluations_per_principal`, how many
      of them one principal runs at once (default: half, at least 1); see
      `legion.evaluation_slots`. `None` restores the default

    Each call replaces only what it names.
    """
    _reject_unknown(config, "configure()")
    validate(dataclasses.replace(Config(), **{**settings.config, **config}))
    for name, value in (
        ("max_concurrent_evaluations", max_concurrent_evaluations),
        ("max_evaluations_per_principal", max_evaluations_per_principal),
    ):
        if value is not _UNSET and value is not None and not _is_positive_integer(value):
            raise ValueError(f"expected {name} to be a positive integer or None, got: {value!r}")
    settings.config.update(config)
    if store is not _UNSET:
        settings.store = store
    if track_usage is not _UNSET:
        settings.track_usage = track_usage
    if rate_limiter is not _UNSET:
        settings.rate_limiter = rate_limiter
    if default_policy is not _UNSET:
        settings.default_policy = default_policy
    if max_concurrent_evaluations is not _UNSET:
        settings.max_concurrent_evaluations = max_concurrent_evaluations
    if max_evaluations_per_principal is not _UNSET:
        settings.max_evaluations_per_principal = max_evaluations_per_principal


def resolve(agent_config: Mapping[str, Any], overrides: Mapping[str, Any]) -> Config:
    """The effective config: defaults, then `configure`, then the agent's, then `overrides`."""
    _reject_unknown(agent_config, "an agent's config")
    _reject_unknown(overrides, "start()")
    config = dataclasses.replace(Config(), **{**settings.config, **agent_config, **overrides})
    validate(config)
    return config


def validate(config: Config) -> None:
    for name in _POSITIVE_OR_NONE:
        value = getattr(config, name)
        if value is not None and not (_is_number(value) and value > 0):
            raise ValueError(f"expected {name} to be a positive number or None, got: {value!r}")
    for name in ("max_bindings_bytes", "max_message_length"):
        value = getattr(config, name)
        if value is not None and not isinstance(value, int):
            raise ValueError(f"expected {name} to be a positive integer or None, got: {value!r}")
    for name in ("max_sub_agents", "max_retries"):
        value = getattr(config, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"expected {name} to be a non-negative integer, got: {value!r}")
    value = config.max_iterations
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"expected max_iterations to be a positive integer, got: {value!r}")
    if config.sandbox_max_memory is not None and config.sandbox_max_memory <= 0:
        raise ValueError(
            "expected sandbox_max_memory to be a positive number of bytes, or None to lift the "
            f"limit, got: {config.sandbox_max_memory!r}"
        )
    value = config.sandbox_max_tool_calls
    if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
        raise ValueError(
            "expected sandbox_max_tool_calls to be a non-negative integer, or None to lift the "
            f"limit, got: {value!r}"
        )
    if config.tool_docs not in (None, "inline", "on_demand"):
        raise ValueError(
            f'expected tool_docs to be "inline" or "on_demand", got: {config.tool_docs!r}'
        )
    if config.binding_scope not in ("iteration", "turn", "conversation"):
        raise ValueError(
            'expected binding_scope to be "iteration", "turn" or "conversation", '
            f"got: {config.binding_scope!r}"
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_positive_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _reject_unknown(given: Mapping[str, Any], where: str) -> None:
    unknown = sorted(set(given) - _FIELDS)
    if unknown:
        raise TypeError(f"{where} got unknown config keys: {', '.join(unknown)}")
