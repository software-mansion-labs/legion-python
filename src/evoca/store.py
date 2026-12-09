"""Persisting conversations across restarts.

Evoca decides when to persist; a store decides where. Give an agent a store
and an id, and it continues the conversation saved under that id:

    agent = await evoca.start(ChatAgent, store=store, agent_id="user_42:chat_7")

The system prompt is rebuilt on every start, so prompt and tool changes apply
to restored conversations. `evoca.configure(store=...)` sets a store for
every agent, and a sub-agent inherits its parent's.

By default an agent saves after appending the user's message and again when
the turn completes, before the caller gets the answer, so an answer is a
commit receipt. A store whose `persistence_frequency` is `"step"` is also
saved after every eval result and recoverable error of a turn, with the
position in the loop, so an interrupted turn can be finished later; see
`evoca.resume` and `evoca.recover_interrupted`. Between the model
choosing to run code and the checkpoint that follows, a crash replays that
code and its side effects.

An `agent_id` names one conversation, not one user: a chat app with several
chats per user keys by the chat. Leave it out and one is generated; read it
back from `agent.agent_id`.

`InMemoryStore` keeps conversations for the life of the process, which suits
tests and development. `evoca.postgres.PostgresStore` keeps them in
Postgres. For anything else, implement the three methods of `Store`.

A store is trusted: whoever can write its rows picks which of the agent
classes defined in the process `resume` and recovery run, and the
conversation they continue. Keep it where only the application writes. A
row names a class, it never makes Evoca import one, and a conversation that
inflates past `MAX_STATE_BYTES` or holds a message Evoca never writes is
refused when it is read.

Usage is saved next to the conversation: one dict per model request, in
order, holding what the provider reported plus `"at"` (milliseconds since the
epoch), `"message_index"` (the position in the stored messages of the
assistant message the request produced, or `None`) and `"evals": 1` when the
request's action ran code. An `Agent.eval` call records `{"at", "evals": 1,
"message_index"}` without tokens. `evoca.configure(track_usage=False)`
turns recording off.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from . import _codec
from .messages import Image, Message, Text

Status = Literal["idle", "running"]
PersistenceFrequency = Literal["turn", "step"]

MAX_STATE_BYTES = 64 * 1024 * 1024
"""How large a conversation may be encoded, before compression. Far more than
any model reads at once; past it a conversation is not saved or loaded."""

_STORED_TYPES = ("user", "assistant", "eval_result", "error")
_PHASES = ("awaiting_llm", "completing")


@dataclass(frozen=True)
class ExecutorState:
    """Where an interrupted turn stood at its last step checkpoint.

    `"awaiting_llm"` continues with a model request under the saved counters;
    `"completing"` had its final result and finishes without one.
    """

    phase: Literal["awaiting_llm", "completing"]
    iteration: int
    retries: int


@dataclass(frozen=True)
class ConversationState:
    """A conversation as a store keeps it.

    `messages` leave out the system prompt. `bindings` are the variables of
    generated code in the form the agent's sandbox keeps them: text, numbers,
    lists, dicts and bytes, or `None` for none. `executor_state` is `None`
    except in the checkpoint of a turn in progress, which also carries
    `base_bindings`: what the turn goes back to when it ends under
    `binding_scope="turn"`.
    """

    messages: tuple[Message, ...] = ()
    bindings: Any = None
    base_bindings: Any = None
    executor_state: ExecutorState | None = None

    @property
    def unfinished_turn(self) -> bool:
        """Whether the conversation stopped mid-turn: behind a checkpoint, or on a
        user message with nothing after it. Only such a turn is resumed or recovered."""
        if self.executor_state is not None:
            return True
        return bool(self.messages) and self.messages[-1].type == "user"

    def dumps(self) -> bytes:
        """A compact, self-contained encoding for stores that keep bytes."""
        plain = _codec.dumps(_state_to_plain(self))
        if len(plain) > MAX_STATE_BYTES:
            raise ValueError(f"the conversation is over {MAX_STATE_BYTES} bytes and is not saved")
        return zlib.compress(plain, 6)

    @classmethod
    def loads(cls, data: bytes) -> ConversationState:
        """Reads what `dumps` wrote. Raises `ValueError` for anything it would not write."""
        inflater = zlib.decompressobj()
        plain = inflater.decompress(data, MAX_STATE_BYTES)
        if inflater.unconsumed_tail or not inflater.eof:
            raise ValueError(
                f"the stored conversation is over {MAX_STATE_BYTES} bytes or cut short"
            )
        return _state_from_plain(_codec.loads(plain))


@dataclass(frozen=True)
class Payload:
    """What a store is given and gives back.

    A payload is a partial update: `agent_id` is required and a `None` in any
    other field means "keep what is stored". `agent_class` is the agent
    class's `module.QualifiedName`.
    """

    agent_id: str
    agent_class: str | None = None
    parent_agent_id: str | None = None
    status: Status | None = None
    started_at: datetime.datetime | None = None
    conversation_state: ConversationState | None = None
    usage: list[dict[str, Any]] | None = None
    ratelimit_metadata: Mapping[str, Any] | None = None

    def merged_into(self, stored: Payload | None) -> Payload:
        """The stored payload with this update applied."""
        if stored is None:
            return self
        given = {
            column.name: getattr(self, column.name)
            for column in dataclasses.fields(self)
            if column.name != "agent_id" and getattr(self, column.name) is not None
        }
        return dataclasses.replace(stored, **given)


class Store(Protocol):
    """Where conversations are kept. Implement these three methods.

    A store may also set `persistence_frequency = "step"` to be saved at every
    step of a turn rather than at its start and end. One that several
    processes share may define two more async methods: `claim(agent_id)`,
    returning whether this process got the id, and `release(agent_id)`,
    giving one claim up. Evoca holds a claim for every turn of the model and
    while a start reads and saves the row, so turns that would overlap across
    processes fail with `ClaimedElsewhere`, and recovery skips turns a live
    process is running. Without them, turns and recovery are kept apart
    within one process only. See `evoca.postgres.PostgresStore.claim`.
    """

    async def get(self, agent_id: str) -> Payload | None:
        """The payload saved under `agent_id`, or `None`."""
        ...

    async def list(self, limit: int) -> list[Payload]:
        """The `limit` most recently saved payloads, newest first."""
        ...

    async def save(self, payload: Payload) -> None:
        """Applies a partial update, creating the row when there is none.

        Fields that are `None` must keep their stored value. Raise when the
        payload cannot be saved.
        """
        ...


def persistence_frequency(store: Store | None) -> PersistenceFrequency:
    frequency = getattr(store, "persistence_frequency", "turn")
    if frequency not in ("turn", "step"):
        raise ValueError(
            f'{type(store).__name__}.persistence_frequency must be "turn" or "step", '
            f"got: {frequency!r}"
        )
    return frequency


class InMemoryStore:
    """Keeps conversations in a dict, for tests and development."""

    def __init__(self, *, persistence_frequency: PersistenceFrequency = "turn") -> None:
        self.persistence_frequency = persistence_frequency
        self._rows: dict[str, Payload] = {}
        self._updated: dict[str, int] = {}
        self._saves = 0

    async def get(self, agent_id: str) -> Payload | None:
        return self._rows.get(agent_id)

    async def list(self, limit: int) -> list[Payload]:
        newest_first = sorted(self._rows, key=self._updated.__getitem__, reverse=True)
        return [self._rows[agent_id] for agent_id in newest_first[:limit]]

    async def save(self, payload: Payload) -> None:
        if not isinstance(payload, Payload) or not isinstance(payload.agent_id, str):
            raise TypeError(f"expected a Payload with a string agent_id, got: {payload!r}")
        self._saves += 1
        self._updated[payload.agent_id] = self._saves
        self._rows[payload.agent_id] = payload.merged_into(self._rows.get(payload.agent_id))


def _state_to_plain(state: ConversationState) -> dict[str, Any]:
    executor_state = state.executor_state
    return {
        "messages": [_message_to_plain(message) for message in state.messages],
        "bindings": state.bindings,
        "base_bindings": state.base_bindings,
        "executor_state": dataclasses.asdict(executor_state) if executor_state else None,
    }


def _state_from_plain(plain: Any) -> ConversationState:
    if not isinstance(plain, Mapping) or not isinstance(plain.get("messages", []), list):
        raise ValueError(f"not a stored conversation: {type(plain).__name__}")
    return ConversationState(
        messages=tuple(_message_from_plain(message) for message in plain.get("messages", [])),
        bindings=plain.get("bindings"),
        base_bindings=plain.get("base_bindings"),
        executor_state=_executor_state_from_plain(plain.get("executor_state")),
    )


def _executor_state_from_plain(plain: Any) -> ExecutorState | None:
    if plain is None:
        return None
    if (
        isinstance(plain, Mapping)
        and set(plain) == {"phase", "iteration", "retries"}
        and plain["phase"] in _PHASES
        and all(_count(plain[name]) for name in ("iteration", "retries"))
    ):
        return ExecutorState(plain["phase"], plain["iteration"], plain["retries"])
    raise ValueError(f"not a stored checkpoint: {plain!r}"[:200])


def _message_to_plain(message: Message) -> dict[str, Any]:
    content: Any = message.content
    if not isinstance(content, str):
        content = [
            {"text": part.text}
            if isinstance(part, Text)
            else {"data": part.data, "media_type": part.media_type, "url": part.url}
            for part in content
        ]
    return {"type": message.type, "content": content, "at": message.at}


def _message_from_plain(plain: Any) -> Message:
    if (
        not isinstance(plain, Mapping)
        or plain.get("type") not in _STORED_TYPES
        or not _count(plain.get("at"))
    ):
        raise ValueError(f"not a stored message: {plain!r}"[:200])
    content = plain.get("content")
    if isinstance(content, list):
        content = tuple(_part_from_plain(part) for part in content)
    elif not isinstance(content, str):
        raise ValueError(f"not a stored message: {plain!r}"[:200])
    return Message(type=plain["type"], content=content, at=plain["at"])


def _part_from_plain(plain: Any) -> Text | Image:
    if isinstance(plain, Mapping) and set(plain) == {"text"} and isinstance(plain["text"], str):
        return Text(plain["text"])
    if isinstance(plain, Mapping) and set(plain) == {"data", "media_type", "url"}:
        data, media_type, url = plain["data"], plain["media_type"], plain["url"]
        if (
            isinstance(data, (bytes, type(None)))
            and isinstance(media_type, (str, type(None)))
            and isinstance(url, (str, type(None)))
        ):
            with contextlib.suppress(ValueError):
                return Image(data=data, media_type=media_type, url=url)
    raise ValueError(f"not a part of a stored message: {plain!r}"[:200])


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
