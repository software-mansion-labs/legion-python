from __future__ import annotations

import asyncio
import inspect
import os
import pathlib
from collections.abc import Callable
from typing import Any

import pytest

import legion
from legion import agent as agents
from legion import config as configuration
from legion import llm, telemetry
from legion.llm import Completion


def _load_env_file() -> None:
    """Reads the project's .env for the live tests, without overriding the environment."""
    path = pathlib.Path(__file__).parent.parent / ".env"
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name and not name.startswith("#"):
            os.environ.setdefault(name.removeprefix("export ").strip(), value.strip().strip("\"'"))


if os.environ.get("LEGION_LIVE_TESTS") == "1":
    _load_env_file()
    # The key belongs to api.openai.com, whatever endpoint the shell exports.
    os.environ.pop("OPENAI_BASE_URL", None)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    live = os.environ.get("LEGION_LIVE_TESTS") == "1" and bool(os.environ.get("OPENAI_API_KEY"))
    skip = pytest.mark.skip(reason="live model tests need LEGION_LIVE_TESTS=1 and OPENAI_API_KEY")
    for item in items:
        if "live" in item.keywords and not live:
            item.add_marker(skip)


def reply(result: Any, **usage: Any) -> Completion:
    return Completion({"action": "return", "code": "", "result": result}, usage)


def run_code(code: str, **usage: Any) -> Completion:
    return Completion({"action": "eval_and_complete", "code": code, "result": ""}, usage)


def continue_with(code: str, **usage: Any) -> Completion:
    return Completion({"action": "eval_and_continue", "code": code, "result": ""}, usage)


class ScriptedModel:
    """A model that answers from a script.

    The script is a list, answered in order, or a function of the request.
    An entry is a `Completion`, an action dict, an exception to raise, or a
    function of the messages (which may be async) returning one of those.
    """

    def __init__(self) -> None:
        self.script: list[Any] | Callable[..., Any] = []
        self.requests: list[dict[str, Any]] = []

    def answers(self, *entries: Any) -> None:
        self.script = list(entries)

    def answers_with(self, function: Callable[..., Any]) -> None:
        self.script = function

    async def generate_object(self, model: str, messages: Any, schema: Any) -> Completion:
        messages = list(messages)
        self.requests.append({"model": model, "messages": messages, "schema": schema})
        if callable(self.script):
            entry = self.script(messages)
        else:
            if not self.script:
                raise AssertionError("the scripted model ran out of answers")
            entry = self.script.pop(0)
        if callable(entry):
            entry = entry(messages)
        if inspect.isawaitable(entry):
            entry = await entry
        if isinstance(entry, BaseException):
            raise entry
        if isinstance(entry, Completion):
            return entry
        return Completion(entry, {})


@pytest.fixture(autouse=True)
async def clean_state():
    saved = configuration.settings
    configuration.settings = configuration.Settings()
    yield
    for agent in list(agents._agents.values()):
        agent.cancel()
    await asyncio.sleep(0)
    agents._agents.clear()
    configuration.settings = saved
    for handler_id in list(telemetry._handlers):
        telemetry.detach(handler_id)


@pytest.fixture
def model():
    scripted = ScriptedModel()
    llm.register("scripted", scripted)
    legion.configure(model="scripted:test")
    yield scripted
    llm.unregister("scripted")


@pytest.fixture
def events():
    """Collects telemetry events as (name, measurements, metadata)."""
    collected: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    names = [
        "legion.agent.started",
        "legion.agent.stopped",
        "legion.eval_guard.denied",
        "legion.rate_limit.exceeded",
    ]
    for span in (
        "legion.agent.message",
        "legion.iteration",
        "legion.llm.request",
        "legion.sandbox.eval",
        "legion.mcp.call",
    ):
        names += [f"{span}.start", f"{span}.stop", f"{span}.exception"]
    telemetry.attach("test-events", names, lambda *event: collected.append(event))
    return collected
