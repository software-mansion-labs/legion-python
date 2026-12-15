"""Model access: one structured request, behind `provider:model` strings.

Legion asks a model for exactly one thing, a JSON object that matches a
schema, so a provider is one method. `openai` ships, built on the official
SDK, and with it every server that speaks the OpenAI Chat Completions API:

    from legion import llm
    from legion.llm.openai import OpenAIProvider

    llm.register("lmstudio", OpenAIProvider(base_url="http://localhost:1234/v1", api_key="-"))

    class LocalAgent(Agent):
        "Answers from a model on this machine."
        config = {"model": "lmstudio:qwen3-8b"}

`ollama` is registered the same way, pointed at `localhost:11434`. For another
SDK, register any object with a `generate_object` method.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..messages import Message


@dataclass(frozen=True)
class Completion:
    """A model's answer to one request.

    `object` is the JSON object the model produced, or `None` when the
    response held none. `usage` is what the provider reported for the
    request, keyed by text; a `"total_tokens"` entry is what token rate
    limits count.
    """

    object: Mapping[str, Any] | None
    usage: Mapping[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    async def generate_object(
        self, model: str, messages: Sequence[Message], schema: Mapping[str, Any]
    ) -> Completion:
        """Asks `model` to continue `messages` with one JSON object matching `schema`.

        `model` is the part of the model string after the provider's name.
        Raise on a failed request: Legion feeds the failure back to the loop
        and retries, up to the agent's `max_retries`.
        """
        ...


_providers: dict[str, Provider] = {}
_factories: dict[str, Callable[[], Provider]] = {}


def register(name: str, provider: Provider) -> None:
    """Serves model strings that start with `name:` from `provider`."""
    _providers[name] = provider


def unregister(name: str) -> None:
    _providers.pop(name, None)


async def generate_object(
    model: str, messages: Sequence[Message], schema: Mapping[str, Any]
) -> Completion:
    """One structured request to the model a `provider:model` string names."""
    provider, model_name = resolve(model)
    return await provider.generate_object(model_name, messages, schema)


def resolve(model: str) -> tuple[Provider, str]:
    """The provider a `provider:model` string names, and the model name it is given.

    Builds a built-in provider on first use, so a malformed string, an
    unknown provider, a missing SDK or missing credentials raise here, before
    any request. Legion calls it before every turn, so these fail the call
    instead of being retried as failed requests.
    """
    provider_name, separator, model_name = (
        model.partition(":") if isinstance(model, str) else ("", "", "")
    )
    if not separator or not provider_name or not model_name:
        raise ValueError(f'expected a "provider:model" string, got: {model!r}')
    return _provider(provider_name), model_name


def _provider(name: str) -> Provider:
    if name not in _providers:
        if name not in _factories:
            known = ", ".join(sorted({*_providers, *_factories}))
            raise LookupError(
                f"no model provider named {name!r} (known: {known}); "
                "add one with legion.llm.register()"
            )
        _providers[name] = _factories[name]()
    return _providers[name]


def _openai() -> Provider:
    from .openai import OpenAIProvider

    return OpenAIProvider()


def _ollama() -> Provider:
    from .openai import OpenAIProvider

    return OpenAIProvider(base_url="http://localhost:11434/v1", api_key="ollama")


# Built lazily, so the SDK is imported and a key looked for only when a model is called.
_factories.update(openai=_openai, ollama=_ollama)
