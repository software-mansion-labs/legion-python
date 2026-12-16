"""How many evaluations of generated code run at once.

Rate limits count what each identity spends over a window of time; nothing
in them stops many callers from evaluating at the same moment. Slots do.
Every evaluation - a step of an agent's loop, `Agent.eval`, an MCP `repl`
call - takes one of the process's slots before its code runs, and frees it
once nothing it started is still running: its code has ended, and so has
every tool call it made. Both caps are set with `legion.configure`:

    legion.configure(max_concurrent_evaluations=16, max_evaluations_per_principal=4)

- `max_concurrent_evaluations` - how many evaluations run at once. Default:
  one per CPU.
- `max_evaluations_per_principal` - how many of them one principal runs at
  once, so one caller cannot make everyone else's evaluations time out.
  Default: half of `max_concurrent_evaluations`, at least 1.

The principal of an MCP `repl` call is its caller (see "Limits" in
`legion.mcp`). Evaluations without one, as are those the application runs
itself, have no cap of their own. Each event loop keeps slots of its own;
an application runs one.

Size `max_concurrent_evaluations` to the memory the process has: an
evaluation holds a worker process with up to its `sandbox_max_memory`, and
its slot also carries the evaluations its sub-agents run meanwhile (see
below), up to 1 + `max_sub_agents` + `max_sub_agents`^2 sandboxes when
sub-agents delegate once more.

## Waiting for a slot

An evaluation that finds no slot free waits for one, first come, first
served, except that one whose principal already runs as many as it may does
not hold up those behind it. The wait counts against its `sandbox_timeout`:
the code gets what is left of it. When no slot frees up in time, the code
does not run and the evaluation fails with "evaluation timed out after N
seconds waiting for a free evaluation slot; the code did not run, so try
again". It still counts towards a `max_evals` rate limit, like any
evaluation that fails.

## Tool calls hold the slot

A plain `def` tool method runs on a thread, and nothing can stop a thread:
when its evaluation times out, the call runs on to its end. It keeps the
evaluation's slot taken until it returns, so the evaluations after it wait
instead of piling more work on the host. `async` methods are cancelled when
their evaluation ends and free the slot as soon as they stop. A question
pending in `HumanTool` holds the slot too. Once per evaluation, calls still
running `sandbox_timeout` seconds after it ended are reported as the
`legion.sandbox.tool_calls_overdue` telemetry event.

## Sub-agents run on their parent's slot

An evaluation that waits on a sub-agent, through `AgentTool.call` or
`AgentTool.parallel`, would deadlock if the sub-agent's evaluation waited for
a slot of its own while every slot is held by such parents. So work started
from inside an evaluation, by its tool calls, runs on that evaluation's
slot, and an evaluation of a sub-agent runs on the slot of its parent's
evaluation: the one under way, or the one still waiting, once it gets a
slot. One slot can carry an evaluation and those of its descendants, and it
frees up when the last of them ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import os
import time
import weakref
from collections.abc import AsyncIterator, Callable, Hashable
from dataclasses import dataclass
from typing import Any

from . import telemetry
from .errors import EvalError


class GivenUp(EvalError):
    """The caller gave up on an evaluation before its code ran."""


class Share:
    """A cap on the slots some evaluations hold at once: `total` in all and
    `per_principal` for any one principal among them. `None` lifts either."""

    def __init__(self, total: int | None = None, per_principal: int | None = None) -> None:
        self._total = total
        self._per_principal = per_principal
        self._taken = 0
        self._taken_by: dict[Hashable, int] = {}

    def limits(self) -> tuple[int | None, int | None]:
        return self._total, self._per_principal

    def free(self, principal: Hashable | None) -> bool:
        total, per_principal = self.limits()
        if total is not None and self._taken >= total:
            return False
        return (
            principal is None
            or per_principal is None
            or self._taken_by.get(principal, 0) < per_principal
        )

    def grant(self, principal: Hashable | None) -> None:
        self._taken += 1
        if principal is not None:
            self._taken_by[principal] = self._taken_by.get(principal, 0) + 1

    def give_back(self, principal: Hashable | None) -> None:
        self._taken -= 1
        if principal is not None:
            left = self._taken_by.pop(principal) - 1
            if left:
                self._taken_by[principal] = left


class _ProcessShare(Share):
    """Every slot of the process, read from `legion.configure` each time."""

    def limits(self) -> tuple[int | None, int | None]:
        from . import config as configuration

        settings = configuration.settings
        total = settings.max_concurrent_evaluations or _cpus()
        per_principal = settings.max_evaluations_per_principal or max(1, total // 2)
        return total, per_principal


class Claim:
    """How one call takes its slot, for a caller that may give up on it: the
    principal it runs for and a share of the slots, besides the process's, it
    is taken out of."""

    def __init__(self, principal: Hashable | None = None, share: Share | None = None) -> None:
        self.principal = principal
        self.share = share
        self.started = False
        self.given_up: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def give_up(self) -> bool:
        """Gives up on the call, so its code does not start if it has not, and
        returns whether it had."""
        if not self.given_up.done():
            self.given_up.set_result(None)
        return self.started


@contextlib.asynccontextmanager
async def slot_for(
    agent: Any, timeout: float | None, claim: Claim | None = None
) -> AsyncIterator[float | None]:
    """Holds a slot for an evaluation of `agent` while the block runs, and
    yields the seconds of `timeout` the wait for it left.

    Raises `EvalError` when no slot frees up within `timeout`, and `GivenUp`
    when `claim` is given up first; the block does not run then. The slot
    stays taken past the block for as long as tool calls it started run.
    """
    pool = _pool()
    slot, remaining = await _take(pool, agent, timeout, claim)
    if claim is not None:
        claim.started = True
    calls = _ToolCalls(slot)
    slot_token = _held.set(slot)
    calls_token = _calls.set(calls)
    pool.adopt(agent.agent_id, slot)
    try:
        yield remaining
    finally:
        _calls.reset(calls_token)
        _held.reset(slot_token)
        if pool.slot_of_agent.get(agent.agent_id) is slot:
            del pool.slot_of_agent[agent.agent_id]
        calls.report_overdue(type(agent), timeout)
        slot.leave()


def tool_call_started(label: str) -> Callable[[], None]:
    """Counts a call to the tool method `label` as running in the evaluation
    under way, holding its slot, until the function returned is called, once,
    from any thread. A sandbox calls it for every tool call it runs."""
    calls = _calls.get()
    loop = asyncio.get_running_loop()
    if calls is None or calls.slot.pool is not _pools.get(loop):
        return _nothing
    calls.started(label)

    def finished() -> None:
        # A thread may return after the loop closed, and its slots with it.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(calls.finished, label)

    return finished


class _Slot:
    """A slot taken: the evaluations on it and the tool calls they started
    that still run. The last of them to end frees it."""

    def __init__(self, pool: _Pool, principal: Hashable | None, shares: tuple[Share, ...]) -> None:
        self.pool = pool
        self.principal = principal
        self.shares = shares
        self.users = 1

    def join(self) -> None:
        self.users += 1

    def leave(self) -> None:
        self.users -= 1
        if self.users == 0:
            for share in self.shares:
                share.give_back(self.principal)
            self.pool.wake()


@dataclass
class _Waiter:
    principal: Hashable | None
    shares: tuple[Share, ...]
    parent_agent_id: str | None
    granted: asyncio.Future[_Slot]


class _Pool:
    """The slots of one event loop: the process's share, the evaluations
    waiting, in order, and the slot of each agent's evaluation under way."""

    def __init__(self) -> None:
        self.process = _ProcessShare()
        self.waiting: list[_Waiter] = []
        self.slot_of_agent: dict[str, _Slot] = {}

    def free(self, principal: Hashable | None, shares: tuple[Share, ...]) -> bool:
        return all(share.free(principal) for share in shares)

    def grant(self, principal: Hashable | None, shares: tuple[Share, ...]) -> _Slot:
        for share in shares:
            share.grant(principal)
        return _Slot(self, principal, shares)

    def wake(self) -> None:
        for waiter in list(self.waiting):
            # A waiter whose task was cancelled leaves the queue only when the
            # task next runs, which may be after this.
            if waiter.granted.done():
                self.waiting.remove(waiter)
            elif self.free(waiter.principal, waiter.shares):
                self.waiting.remove(waiter)
                waiter.granted.set_result(self.grant(waiter.principal, waiter.shares))

    def adopt(self, agent_id: str, slot: _Slot) -> None:
        """Makes `slot` the one of `agent_id`'s evaluation, and puts the
        evaluations of its sub-agents waiting for a slot on it."""
        self.slot_of_agent[agent_id] = slot
        for waiter in list(self.waiting):
            if waiter.parent_agent_id == agent_id and not waiter.granted.done():
                self.waiting.remove(waiter)
                slot.join()
                waiter.granted.set_result(slot)

    def abandon(self, waiter: _Waiter) -> None:
        """Takes `waiter` out of the queue, giving back a slot granted to it
        in the same pass its wait ended."""
        if waiter in self.waiting:
            self.waiting.remove(waiter)
        if not waiter.granted.done():
            waiter.granted.cancel()
        elif not waiter.granted.cancelled():
            waiter.granted.result().leave()


class _ToolCalls:
    """The tool calls of one evaluation still running, by tool method."""

    def __init__(self, slot: _Slot) -> None:
        self.slot = slot
        self.running: dict[str, int] = {}

    def started(self, label: str) -> None:
        self.slot.join()
        self.running[label] = self.running.get(label, 0) + 1

    def finished(self, label: str) -> None:
        left = self.running.pop(label) - 1
        if left:
            self.running[label] = left
        self.slot.leave()

    def report_overdue(self, agent_class: type, timeout: float | None) -> None:
        if self.running and timeout is not None:
            asyncio.get_running_loop().call_later(timeout, self._report, agent_class)

    def _report(self, agent_class: type) -> None:
        # No call starts once the evaluation has ended, so none running now
        # means every one returned in time.
        if self.running:
            telemetry.emit(
                "legion.sandbox.tool_calls_overdue",
                {"tool_calls": sum(self.running.values())},
                {"agent": agent_class, "running": dict(self.running)},
            )


_pools: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _Pool] = weakref.WeakKeyDictionary()
# A plain tool method runs in a copy of its evaluation's context, on a thread
# that may run an event loop of its own: these are used only on their pool's loop.
_held: contextvars.ContextVar[_Slot | None] = contextvars.ContextVar(
    "legion_evaluation_slot", default=None
)
_calls: contextvars.ContextVar[_ToolCalls | None] = contextvars.ContextVar(
    "legion_tool_calls", default=None
)


def _pool() -> _Pool:
    loop = asyncio.get_running_loop()
    pool = _pools.get(loop)
    if pool is None:
        pool = _pools[loop] = _Pool()
    return pool


async def _take(
    pool: _Pool, agent: Any, timeout: float | None, claim: Claim | None
) -> tuple[_Slot, float | None]:
    parent_agent_id = agent.parent_agent_id
    parent = None if parent_agent_id is None else pool.slot_of_agent.get(parent_agent_id)
    for shared in (_held.get(), parent):
        if shared is not None and shared.users > 0 and shared.pool is pool:
            shared.join()
            return shared, timeout

    if claim is not None and claim.given_up.done():
        raise GivenUp("The call was given up before its code ran.")
    principal = None if claim is None else claim.principal
    shares: tuple[Share, ...] = (pool.process,)
    if claim is not None and claim.share is not None:
        shares = (pool.process, claim.share)
    queued_ahead = any(
        pool.free(waiter.principal, waiter.shares)
        for waiter in pool.waiting
        if not waiter.granted.done()
    )
    if pool.free(principal, shares) and not queued_ahead:
        return pool.grant(principal, shares), timeout

    waiting_since = time.monotonic()
    waiter = _Waiter(principal, shares, parent_agent_id, asyncio.get_running_loop().create_future())
    pool.waiting.append(waiter)
    watched: list[asyncio.Future[Any]] = [waiter.granted]
    if claim is not None:
        watched.append(claim.given_up)
    try:
        await asyncio.wait(watched, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:
        pool.abandon(waiter)
        raise

    remaining = None if timeout is None else timeout - (time.monotonic() - waiting_since)
    if claim is not None and claim.given_up.done():
        pool.abandon(waiter)
        raise GivenUp("The call was given up before its code ran.")
    if not waiter.granted.done() or (remaining is not None and remaining <= 0):
        pool.abandon(waiter)
        raise EvalError(
            f"evaluation timed out after {timeout:g} seconds waiting for a free evaluation "
            "slot; the code did not run, so try again"
        )
    return waiter.granted.result(), remaining


def _cpus() -> int:
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    return count or 1


def _nothing() -> None:
    return None
