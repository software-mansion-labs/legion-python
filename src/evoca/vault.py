"""Request-scoped values for tools, out of reach of generated code.

A vault is a set of named values that follows the flow of a request the way
`contextvars` do: whatever is put here before an agent starts is visible to
the agent's tools, to its sub-agents and to everything they call, and never
to the code the model writes, which runs in another process and can only
call tool methods.

    vault.put("current_user", user)
    answer = await evoca.execute(SupportAgent, "Where is my order?")

    class OrdersTool(Tool):
        def my_orders(self):
            return orders.list(vault.get("current_user"))

Your own `contextvars.ContextVar`s travel the same way; the vault is for
values handed over explicitly, with `start(..., vault={...})` when the agent
is started away from the request, or with `agent.eval(..., vault={...})` for
one call.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from types import MappingProxyType
from typing import Any

_values: contextvars.ContextVar[Mapping[str, Any]] = contextvars.ContextVar(
    "evoca_vault", default=MappingProxyType({})
)


def get(key: str, default: Any = None) -> Any:
    """The value stored under `key` for the current request, or `default`."""
    return _values.get().get(key, default)


def put(key: str, value: Any) -> None:
    """Stores a value for the rest of the current request and whatever it starts."""
    merge({key: value})


def merge(values: Mapping[str, Any]) -> None:
    """Stores several values at once."""
    _values.set(MappingProxyType({**_values.get(), **values}))


def snapshot() -> dict[str, Any]:
    """Every value visible to the current request."""
    return dict(_values.get())


@contextmanager
def scope(values: Mapping[str, Any]) -> Iterator[None]:
    """Stores values for the duration of a `with` block only."""
    token = _values.set(MappingProxyType({**_values.get(), **values}))
    try:
        yield
    finally:
        _values.reset(token)
