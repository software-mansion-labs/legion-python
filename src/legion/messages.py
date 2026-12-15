"""Conversation messages and the content an application may send to an agent."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

MessageType = Literal["system", "user", "assistant", "eval_result", "error"]

_ROLES = {
    "system": "system",
    "user": "user",
    "assistant": "assistant",
    "eval_result": "user",
    "error": "user",
}


@dataclass(frozen=True)
class Text:
    """A text part of a message with several parts."""

    text: str


@dataclass(frozen=True)
class Image:
    """An image sent to the model: inline `data` with its `media_type`, or a `url`.

    Image(data=png_bytes, media_type="image/png")
    Image(url="https://example.com/photo.png")
    """

    data: bytes | None = None
    media_type: str | None = None
    url: str | None = None

    def __post_init__(self) -> None:
        if (self.data is None) == (self.url is None):
            raise ValueError("an Image takes either data and media_type, or a url")
        if self.data is not None and not self.media_type:
            raise ValueError("an Image built from data needs its media_type")


Part = Text | Image


@dataclass(frozen=True)
class Message:
    """One message of a conversation.

    `type` tells an eval result or an error fed back to the model from what
    the user wrote; both reach the model in the `user` role. `at` is when the
    message was created, in milliseconds since the epoch.
    """

    type: MessageType
    content: str | tuple[Part, ...]
    at: int = field(default_factory=lambda: now())

    @property
    def role(self) -> Literal["system", "user", "assistant"]:
        return _ROLES[self.type]  # type: ignore[return-value]


def now() -> int:
    """The current time in milliseconds since the epoch."""
    return time.time_ns() // 1_000_000


def user_content(message: Any, max_length: int | None) -> str | tuple[Part, ...]:
    """What an application passed to `call`, as the content of a user message.

    Text is truncated to `max_length` bytes; image data and URLs pass through
    untouched, since cutting them corrupts them. Anything that is neither
    text nor parts is sent as its `repr`.
    """
    if isinstance(message, str):
        return truncate(message, max_length)
    if isinstance(message, Image):
        return (message,)
    if isinstance(message, Text):
        return (Text(truncate(message.text, max_length)),)
    if _is_parts(message):
        return tuple(
            Text(truncate(part.text, max_length)) if isinstance(part, Text) else part
            for part in message
        )
    return truncate(repr(message), max_length)


def truncate(content: str, max_length: int | None) -> str:
    """Cuts text to `max_length` bytes of UTF-8, on a character boundary, and says so."""
    if max_length is None:
        return content
    encoded = content.encode("utf-8", "replace")
    if len(encoded) <= max_length:
        return content
    kept = encoded[:max_length].decode("utf-8", "ignore")
    dropped = len(encoded) - len(kept.encode("utf-8"))
    return f"{kept}\n\n[... truncated {dropped} bytes ...]"


def _is_parts(message: Any) -> bool:
    return (
        isinstance(message, Sequence)
        and not isinstance(message, (str, bytes))
        and all(isinstance(part, (Text, Image)) for part in message)
    )
