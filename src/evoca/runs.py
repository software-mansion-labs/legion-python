"""Running agents on tasks: one-off runs, runs composed in code, and runs picked up again."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Sequence
from typing import Any

from . import config as configuration
from .agent import Agent, class_named, current_agent, lookup, start, valid_agent_id
from .errors import AlreadyStarted, Cancelled, NotRecoverable, NotResumable
from .rate_limiter import RateLimit
from .store import Payload, Store

_logger = logging.getLogger("evoca")

Step = tuple[type[Agent], str | Callable[[Any], Any]]


async def execute(agent_class: type[Agent], task: Any, **options: Any) -> Any:
    """Runs an agent on a single task and returns the result.

        summary = await evoca.execute(ResearchAgent, "Summarize the asyncio tutorial")

    Starts a temporary agent, waits for the task to complete, then stops it.
    Takes the options of `start`, so a one-off run can continue and persist a
    conversation with `store` and `agent_id`. When a running agent already
    owns the `agent_id`, the task is sent to it instead and it is left
    running.

    Raises a `Cancelled` subclass when the turn ends without an answer:
    `MaxIterationsReached`, `MaxRetriesReached` or `RateLimited`.
    """
    try:
        agent = await start(agent_class, **options)
    except AlreadyStarted as error:
        return await error.agent.call(task)

    try:
        result = await agent.call(task)
    except Cancelled:
        await agent.stop()
        raise
    except BaseException:
        agent.cancel()
        raise
    await agent.stop()
    return result


async def parallel(
    tasks: Sequence[tuple[type[Agent], Any]],
    *,
    timeout: float | None = None,
    _owner: Agent | None = None,
) -> list[Any]:
    """Runs several agents at once and returns their results in task order.

        research, analysis = await evoca.parallel([
            (ResearchAgent, "Find recent asyncio blog posts"),
            (AnalysisAgent, "Summarize market trends"),
        ])

    The first run that is cancelled or fails raises, and the others are
    stopped. So does `timeout`, in seconds, with `TimeoutError`.
    """
    runs = [
        asyncio.ensure_future(execute(agent_class, task, _owner=_owner))
        for agent_class, task in tasks
    ]
    try:
        async with asyncio.timeout(timeout):
            return list(await asyncio.gather(*runs))
    finally:
        for run in runs:
            run.cancel()


async def pipeline(steps: Sequence[Step]) -> Any:
    """Runs agents one after another and returns the last result.

    A step's task is text, or a function that builds the task from the
    previous step's result:

        post = await evoca.pipeline([
            (ResearchAgent, "Find recent Python news"),
            (WriterAgent, lambda research: f"Write a summary based on: {research}"),
            (EditorAgent, lambda draft: f"Polish this draft: {draft}"),
        ])

    A cancelled step raises and the steps after it do not run.
    """
    result = None
    for agent_class, task in steps:
        if callable(task):
            task = task(result)
        elif not isinstance(task, str):
            raise TypeError(f"expected a step's task to be text or a function, got: {task!r}")
        result = await execute(agent_class, task)
    return result


async def resume(agent_id: str, **options: Any) -> Agent:
    """Brings a stored conversation back as a running agent.

    Reads the conversation to learn its agent class, then starts that class
    under the same id. If a turn of the conversation was interrupted - its
    row left `running`, as a crash leaves it - the agent first finishes that
    turn in the background: from a saved checkpoint when the store keeps
    them, or from the user's message with nothing after it. A turn stopped on
    purpose, with `Agent.cancel`, is not run again. If a running agent
    already owns the id, that agent is returned.

    `options` are those of `start`. Rate-limit rules and the vault are not
    stored, so pass `rate_limit` and `vault` again. Raises `NotResumable`
    when the store holds no conversation with an agent class under the id,
    or names a class no module imported so far defines.
    """
    store = _store(options, "resume")
    payload = await store.get(valid_agent_id(agent_id))
    agent_class = class_named(payload.agent_class) if payload and payload.agent_class else None
    if agent_class is None:
        raise NotResumable(f"no resumable conversation is stored under {agent_id!r}")
    try:
        return await start(
            agent_class, **{**options, "agent_id": agent_id, "store": store}, _mode="resume"
        )
    except AlreadyStarted as error:
        return error.agent


async def recover(agent_id: str, **options: Any) -> None:
    """Finishes the turn a stored conversation was interrupted in, then stops.

    Only a root agent's row left `running` mid-turn is recovered: sub-agents
    are not restarted, since their parent replays the code that started them,
    and a row an interrupted `Agent.eval` left running had no turn of the
    agent's own model under way. The turn is not rate limited: it finishes
    work that was already allowed.

    With a store that has a `claim` method, as `PostgresStore` does, the
    turn runs under the claim, so processes recovering at once run it once.

    Raises `NotRecoverable` for anything else and when another process holds
    the claim, `AlreadyStarted` when a running agent owns the id, and
    whatever made the temporary agent fail.
    """
    store = _store(options, "recover")
    agent_id = valid_agent_id(agent_id)
    claim = getattr(store, "claim", None)
    async with claim(agent_id) if claim else contextlib.nullcontext(True) as claimed:
        if not claimed:
            raise NotRecoverable(f"another process is recovering {agent_id!r}")
        agent_class = _recoverable(await store.get(agent_id))
        if agent_class is None:
            raise NotRecoverable(
                f"no interrupted turn of a root agent is stored under {agent_id!r}"
            )
        options = {
            "rate_limit": RateLimit(rules=[]),
            **options,
            "agent_id": agent_id,
            "store": store,
        }
        agent = await start(agent_class, **options, _mode="recover")
        await agent.wait()


async def recover_interrupted(
    stores: Sequence[Store], *, scan_limit: int, concurrency: int = 3
) -> list[str]:
    """Recovers the interrupted turns found in `stores`, as when an application starts.

    Reads the `scan_limit` most recent conversations of every store, recovers
    the ones `recover` accepts with at most `concurrency` under way at once,
    and returns the ids it finished. A turn another process recovered first is
    skipped, and a run that fails is logged and skipped. With a
    `PostgresStore`, each recovery under way holds a connection of its pool,
    so keep the pool larger than `concurrency`. Call it once, after the
    stores are ready, and keep the task so it is not collected:

        recovery = asyncio.create_task(evoca.recover_interrupted([store], scan_limit=100))
    """
    found = [
        (store, payload.agent_id)
        for store in stores
        for payload in await store.list(scan_limit)
        if _recoverable(payload) is not None
    ]
    slots = asyncio.Semaphore(concurrency)

    async def recover_one(store: Store, agent_id: str) -> str | None:
        async with slots:
            try:
                await recover(agent_id, store=store)
            except NotRecoverable:
                return None
            except Exception as error:
                _logger.warning("could not recover %r: %r", agent_id, error)
                return None
            return agent_id

    finished = await asyncio.gather(*(recover_one(store, agent_id) for store, agent_id in found))
    return [agent_id for agent_id in finished if agent_id is not None]


def _recoverable(payload: Payload | None) -> type[Agent] | None:
    if (
        payload is None
        or payload.agent_class is None
        or payload.status != "running"
        or payload.parent_agent_id is not None
        or payload.conversation_state is None
        or not payload.conversation_state.unfinished_turn
    ):
        return None
    return class_named(payload.agent_class)


def _store(options: dict[str, Any], operation: str) -> Store:
    enclosing = current_agent()
    store = (
        options.get("store")
        or (enclosing.store if enclosing else None)
        or configuration.settings.store
    )
    if store is None:
        raise ValueError(
            f"{operation}() requires a store - pass one or set evoca.configure(store=...)"
        )
    return store


__all__ = ["execute", "lookup", "parallel", "pipeline", "recover", "recover_interrupted", "resume"]
