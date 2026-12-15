"""The OpenAI provider, and with a `base_url` any OpenAI-compatible server."""

from __future__ import annotations

import asyncio
import base64
import json
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

from ..messages import Image, Message, Text
from . import Completion


class OpenAIProvider:
    """Structured output through the Chat Completions API of the official SDK.

    Keyword arguments go to `openai.AsyncOpenAI` unchanged: `api_key` and
    `base_url` (read from `OPENAI_API_KEY` and `OPENAI_BASE_URL` when left
    out), `timeout`, `max_retries` and the rest. Needs the `openai` extra:
    `pip install "swmansion-legion[openai]"`. Raises when it is made without credentials.
    """

    def __init__(self, **client_options: Any) -> None:
        try:
            import openai
        except ImportError as error:
            raise ImportError(
                'the openai provider needs the OpenAI SDK: install "swmansion-legion[openai]"'
            ) from error
        self._client_options = client_options
        # An HTTP client belongs to the event loop it first ran on, and an
        # application may run more than one, one after another.
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Any] = (
            weakref.WeakKeyDictionary()
        )
        self._new_client = openai.AsyncOpenAI
        # Built once and dropped, so missing credentials raise here rather than
        # at the first request, where they would be retried as a failed one.
        self._new_client(**client_options)

    def _client(self) -> Any:
        loop = asyncio.get_running_loop()
        if loop not in self._clients:
            self._clients[loop] = self._new_client(**self._client_options)
        return self._clients[loop]

    async def generate_object(
        self, model: str, messages: Sequence[Message], schema: Mapping[str, Any]
    ) -> Completion:
        response = await self._client().chat.completions.create(
            model=model,
            messages=[_message(message) for message in messages],  # type: ignore[misc]
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": _strict(schema)},
            },
        )
        usage = response.usage.model_dump(exclude_none=True) if response.usage else {}
        content = response.choices[0].message.content if response.choices else None
        return Completion(object=_object(content), usage=usage)


def _strict(schema: Any) -> Any:
    """The schema as strict mode takes it: every property required, no others allowed."""
    if not isinstance(schema, Mapping):
        return schema
    strict = dict(schema)
    if isinstance(strict.get("properties"), Mapping):
        strict["properties"] = {name: _strict(item) for name, item in strict["properties"].items()}
        strict["required"] = list(strict["properties"])
        strict["additionalProperties"] = False
    if "items" in strict:
        strict["items"] = _strict(strict["items"])
    for keyword in ("anyOf", "oneOf"):
        if isinstance(strict.get(keyword), list):
            strict[keyword] = [_strict(variant) for variant in strict[keyword]]
    if isinstance(strict.get("$defs"), Mapping):
        strict["$defs"] = {name: _strict(item) for name, item in strict["$defs"].items()}
    return strict


def _object(content: str | None) -> dict[str, Any] | None:
    if not content:
        return None
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _message(message: Message) -> dict[str, Any]:
    if isinstance(message.content, str):
        return {"role": message.role, "content": message.content}
    return {"role": message.role, "content": [_part(part) for part in message.content]}


def _part(part: Text | Image) -> dict[str, Any]:
    if isinstance(part, Text):
        return {"type": "text", "text": part.text}
    if part.url is not None:
        return {"type": "image_url", "image_url": {"url": part.url}}
    assert part.data is not None
    encoded = base64.b64encode(part.data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{part.media_type};base64,{encoded}"}}
