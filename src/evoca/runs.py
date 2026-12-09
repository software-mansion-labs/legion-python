"""Running agents on tasks: one-off runs, runs composed in code, and runs picked up again."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from . import config as configuration
from . import llm
from .agent import Agent, class_named, current_agent, lookup, start, valid_agent_id
from .errors import AlreadyStarted, Cancelled, ClaimedElsewhere, NotRecoverable, NotResumable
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

    The temporary agent belongs to the caller, so a cancelled run is over, as
    after `Agent.cancel`, whether the cancellation reaches the caller or the
    agent first, as at shutdown: neither `resume` nor recovery runs it again.

    Raises what `Agent.call` raises: a `Cancelled` subclass when the turn
    ends without an answer, `MaxIterationsReached`, `MaxRetriesReached` or
    `RateLimited`; `ClaimedElsewhere` when another process is running a turn
    of the conversation; and, before the agent starts, the `ValueError`,
    `LookupError`, `ImportError` or SDK error, such as `openai.OpenAIError`,
    of a model it cannot reach at all.
    """
    running = lookup(options["agent_id"]) if options.get("agent_id") is not None else None
    if running is not None:
        return await running.call(task)
    # A run always asks its model, so a model it cannot reach fails here,
    # before the start saves a row or takes a slot of a rate limit.
    overrides = {"model": options["model"]} if "model" in options else {}
    llm.resolve(configuration.resolve(agent_class.config, overrides).model)
    try:
        agent = await start(agent_class, **options)
    except AlreadyStarted as error:
        return await error.agent.call(task)

    agent._caller_owned = True
    try:
        result = await agent.call(task)
    except (Cancelled, ClaimedElsewhere):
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
    or names a class no module imported so far defines, and
    `ClaimedElsewhere` while another process is running or recovering a
    turn of it.
    """
    store = _store(options, "resume")
    payload = await store.get(valid_agent_id(agent_id))
    if payload is None or payload.agent_class is None:
        raise NotResumable(f"no resumable conversation is stored under {agent_id!r}")
    agent_class = class_named(payload.agent_class)
    if agent_class is None:
        raise NotResumable(_undefined(agent_id, payload.agent_class))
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
    agent's own model under way. `options` are those of `start`. The turn is
    not rate limited, since it finishes work that was already allowed; a
    `rate_limit` given applies only to the sub-agents it starts. The vault
    is not stored, so pass `vault` again.

    The turn runs under the claim on the id that every turn takes, with a
    store that claims ids across processes as `PostgresStore` does, so a
    turn another live process is running, its own or a recovery of it, is
    not run again. Cancelling `recover` interrupts the turn without making
    it final: it stays `running` for a later recovery, and its claim is
    released once the agent has stopped.

    Raises `NotRecoverable` for anything else, when the stored class is one
    no module imported so far defines and when another process is running
    the turn, `AlreadyStarted` when a running agent owns the id, and
    whatever made the temporary agent fail.
    """
    store = _store(options, "recover")
    agent_id = valid_agent_id(agent_id)
    class_name = _interrupted_class(await store.get(agent_id))
    if class_name is None:
        raise NotRecoverable(f"no interrupted turn of a root agent is stored under {agent_id!r}")
    agent_class = class_named(class_name)
    if agent_class is None:
        raise NotRecoverable(_undefined(agent_id, class_name))
    options = {"rate_limit": RateLimit(rules=[]), **options, "agent_id": agent_id, "store": store}
    try:
        agent = await start(agent_class, **options, _mode="recover")
    except ClaimedElsewhere:
        raise NotRecoverable(f"another process is running the turn of {agent_id!r}") from None
    try:
        await agent.wait()
    except asyncio.CancelledError:
        if agent._task is not None:
            agent._task.cancel()
        raise


async def recover_interrupted(
    stores: Sequence[Store],
    *,
    scan_limit: int,
    concurrency: int = 3,
    start_options: Callable[[Payload], Mapping[str, Any]] | None = None,
) -> list[str]:
    """Recovers the interrupted turns found in `stores`, as when an application starts.

    Reads the `scan_limit` most recent conversations of every store, recovers
    the ones `recover` accepts with at most `concurrency` under way at once,
    and returns the ids it finished. A turn a live process is running, its
    own or a recovery of it, is skipped and logged at info level, so every
    process of a rolling deploy may run this on boot. A turn whose stored
    class no module imported so far defines is skipped with a warning that
    names the class, and a run that fails is logged and skipped. Call it
    after the stores are ready, and keep the task so it is not collected:

        recovery = asyncio.create_task(evoca.recover_interrupted([store], scan_limit=100))

    The vault and rate-limit rules are not stored, so a recovered turn runs
    with neither unless `start_options` gives them: it is called with each
    stored conversation about to be recovered and returns the options of
    `start` to recover it with, such as `vault`, config, or `rate_limit` for
    the sub-agents the turn starts, as `recover` takes them:

        def start_options(payload):
            return {"vault": {"user": users[payload.agent_id]}}

    A turn whose process dies after this ran stays `running` until the next
    call, or until the next start of its id, which closes it unanswered, so
    run it again later too, on a timer for example.
    """
    found: list[tuple[Store, Payload]] = []
    for store in stores:
        for payload in await store.list(scan_limit):
            class_name = _interrupted_class(payload)
            if class_name is None:
                continue
            if class_named(class_name) is None:
                _logger.warning(
                    "skipped recovering %r: %s",
                    payload.agent_id,
                    _undefined(payload.agent_id, class_name),
                )
                continue
            found.append((store, payload))
    slots = asyncio.Semaphore(concurrency)

    async def recover_one(store: Store, payload: Payload) -> str | None:
        agent_id = payload.agent_id
        async with slots:
            try:
                options = {} if start_options is None else start_options(payload)
                await recover(agent_id, **{**options, "store": store})
            except NotRecoverable as error:
                _logger.info("skipped recovering %r: %s", agent_id, error)
                return None
            except Exception as error:
                _logger.warning("could not recover %r: %r", agent_id, error)
                return None
            return agent_id

    finished = await asyncio.gather(*(recover_one(store, payload) for store, payload in found))
    return [agent_id for agent_id in finished if agent_id is not None]


def _interrupted_class(payload: Payload | None) -> str | None:
    """The stored class name of a root agent's turn left unfinished, or `None`
    when the stored conversation is anything else."""
    if (
        payload is None
        or payload.status != "running"
        or payload.parent_agent_id is not None
        or payload.conversation_state is None
        or not payload.conversation_state.unfinished_turn
    ):
        return None
    return payload.agent_class


def _undefined(agent_id: str, class_name: str) -> str:
    return (
        f"the conversation stored under {agent_id!r} names the class {class_name}, "
        "which no module imported so far defines"
    )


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
