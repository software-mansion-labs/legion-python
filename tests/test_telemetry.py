"""Telemetry: spans around a turn, and the default logger."""

from __future__ import annotations

import logging

import pytest

import legion
from legion import telemetry
from tests.conftest import continue_with, reply
from tests.support import MathAgent


async def test_a_turn_emits_nested_spans_with_the_agent_id(model, events):
    model.answers(continue_with("x = 1"), reply("done"))
    agent = await legion.start(MathAgent)
    await agent.call("go")

    names = [name.removeprefix("legion.") for name, _, _ in events]
    assert names == [
        "agent.started",
        "agent.message.start",
        "iteration.start",
        "llm.request.start",
        "llm.request.stop",
        "sandbox.eval.start",
        "sandbox.eval.stop",
        "iteration.stop",
        "iteration.start",
        "llm.request.start",
        "llm.request.stop",
        "iteration.stop",
        "agent.message.stop",
    ]
    assert all(metadata["agent_id"] == agent.agent_id for _, _, metadata in events)

    by_name = {name: (measurements, metadata) for name, measurements, metadata in events}
    measurements, metadata = by_name["legion.agent.message.stop"]
    assert measurements["duration"] >= 0
    assert (metadata["message"], metadata["iterations"], metadata["status"]) == ("go", 2, "ok")
    assert metadata["result"] == "done"
    assert by_name["legion.iteration.stop"][1]["action"] == "return"
    assert by_name["legion.sandbox.eval.stop"][1]["success"] is True
    assert by_name["legion.sandbox.eval.start"][1]["code"] == "x = 1"
    assert by_name["legion.llm.request.start"][1]["model"] == "scripted:test"


async def test_a_cancelled_turn_and_a_failed_eval_say_so(model, events):
    model.answers_with(lambda messages: continue_with("1 / 0"))
    with pytest.raises(legion.MaxRetriesReached):
        await legion.execute(MathAgent, "fail")
    message_stop = next(
        metadata for name, _, metadata in events if name == "legion.agent.message.stop"
    )
    assert (message_stop["status"], message_stop["result"]) == ("cancel", "reached_max_retries")
    eval_stop = next(metadata for name, _, metadata in events if name == "legion.sandbox.eval.stop")
    assert eval_stop["success"] is False and "ZeroDivisionError" in eval_stop["error"]


def test_a_span_reports_an_exception_and_lets_it_through():
    seen = []
    telemetry.attach(
        "t", ["legion.x.start", "legion.x.exception"], lambda *event: seen.append(event)
    )
    with pytest.raises(KeyError), telemetry.span("legion.x", {"k": 1}):
        raise KeyError("boom")
    (start, _, _), (failed, measurements, metadata) = seen
    assert (start, failed) == ("legion.x.start", "legion.x.exception")
    assert isinstance(metadata["error"], KeyError) and metadata["k"] == 1
    assert "duration" in measurements


def test_a_failing_handler_is_logged_and_does_not_stop_the_caller(caplog):
    def broken(event, measurements, metadata):
        raise RuntimeError("handler bug")

    telemetry.attach("broken", ["legion.x"], broken)
    with caplog.at_level(logging.ERROR, logger="legion"):
        telemetry.emit("legion.x", {}, {})
    assert "telemetry handler failed for legion.x" in caplog.text
    telemetry.detach("broken")
    telemetry.detach("never-attached")


async def test_the_default_logger_prints_a_readable_run(model, caplog):
    telemetry.attach_default_logger()
    model.answers(continue_with("x = 1"), continue_with("1 / 0"), reply("done"))
    with caplog.at_level(logging.INFO, logger="legion"):
        agent = await legion.start(MathAgent)
        await agent.call("go " + "y" * 200)
        await agent.stop()
    text = caplog.text
    for expected in (
        "agent.started MathAgent",
        "message.start MathAgent 'go yyyy",
        "iteration.start MathAgent #0",
        "llm.start scripted:test messages=2",
        "sandbox.eval.start\n      x = 1",
        "sandbox.eval.stop ok",
        "sandbox.eval.stop error",
        "ZeroDivisionError",
        "iteration.stop MathAgent #1 action=return",
        "message.stop MathAgent iterations=3",
        "agent.stopped MathAgent",
    ):
        assert expected in text, expected
    assert "y" * 100 not in text
    assert agent.agent_id in text
    assert any(record.levelno == logging.WARNING for record in caplog.records)

    telemetry.detach_default_logger()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="legion"):
        await legion.start(MathAgent)
    assert caplog.text == ""


async def test_the_default_logger_can_be_narrowed(model, caplog):
    telemetry.attach_default_logger(level=logging.DEBUG, events=["llm"])
    model.answers(reply("done"))
    with caplog.at_level(logging.DEBUG, logger="legion"):
        await legion.execute(MathAgent, "go")
    assert "llm.start" in caplog.text and "llm.stop" in caplog.text
    assert "message.start" not in caplog.text and "agent.started" not in caplog.text


def test_the_default_logger_warns_of_tool_calls_still_running(caplog):
    telemetry.attach_default_logger(events=["sandbox"])
    with caplog.at_level(logging.INFO, logger="legion"):
        telemetry.emit(
            "legion.sandbox.tool_calls_overdue",
            {"tool_calls": 3},
            {"agent": MathAgent, "running": {"MathTool.random_add": 2, "MathTool.slow": 1}},
        )
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert (
        "sandbox.tool_calls_overdue MathAgent MathTool.random_add=2 MathTool.slow=1"
        in record.getMessage()
    )
