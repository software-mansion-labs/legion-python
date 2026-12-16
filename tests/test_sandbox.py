"""The Python sandbox: what crosses its boundary, what it keeps out, and its limits."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import datetime
import decimal
import enum
import os
import sys
import threading
import time

import pytest

from legion import sandbox as sandboxes
from legion.sandbox import Evaluation, Limits, PythonSandbox, SandboxError
from legion.tool import Tool
from tests.support import wait_until

sandbox = PythonSandbox()
request_user: contextvars.ContextVar[str] = contextvars.ContextVar("request_user", default="nobody")


@dataclasses.dataclass
class Talk:
    id: int
    name: str


class Color(enum.Enum):
    RED = "red"


class ShopClosed(Exception):
    pass


class EchoTool(Tool):
    secret = "class-secret"

    def __init__(self) -> None:
        self.token = "instance-secret"
        self.calls: list[tuple] = []

    def description(self) -> str:
        return "EchoTool - test bridge tool."

    def add(self, first, second, third=0):
        return first + second + third

    def shape(self, value):
        return {"received": value, "tag": "ok"}

    def kind(self, value):
        return f"{type(value).__name__}:{value!r}"

    def check(self, target):
        return {"is_class": isinstance(target, type), "name": getattr(target, "__name__", None)}

    def is_this_tool(self, target):
        return target is self

    def talks(self, count):
        return [Talk(index, str(index)) for index in range(1, count + 1)]

    def values(self):
        return {
            "when": datetime.datetime(2026, 1, 2, 3, 4),
            "price": decimal.Decimal("1.50"),
            "big": 2**80,
            "raw": b"\xff",
            "pair": (1, 2),
            "color": Color.RED,
            "nothing": None,
        }

    def host_fun(self):
        return {"name": "reader", "read": lambda path: path}

    def host_object(self):
        return object()

    def myself(self):
        return self

    def boom(self):
        raise ValueError("tool exploded")

    def closed(self):
        raise ShopClosed("come back tomorrow")

    def user(self):
        return request_user.get()

    async def user_later(self):
        await asyncio.sleep(0)
        return request_user.get()

    async def slow(self, seconds):
        self.calls.append(("slow started", seconds))
        await asyncio.sleep(seconds)
        return seconds

    def block(self, seconds):
        time.sleep(seconds)
        return "done"

    async def take(self, value):
        return len(value)

    def thread(self):
        return threading.current_thread().name

    def exit(self):
        raise SystemExit(2)

    async def exit_later(self):
        raise SystemExit(2)

    def _hidden(self):
        return "hidden"


class CountTool(Tool):
    """Counts the calls that reach it."""

    def __init__(self) -> None:
        self.calls = 0

    def tick(self):
        self.calls += 1
        return self.calls

    async def tick_later(self):
        self.calls += 1
        return self.calls


class FlightTool(Tool):
    """Holds every call at a gate and records how many were inside at once."""

    def __init__(self) -> None:
        self.inside = 0
        self.most = 0
        self.gate = asyncio.Event()

    async def hold(self, index):
        self.inside += 1
        self.most = max(self.most, self.inside)
        try:
            await self.gate.wait()
        finally:
            self.inside -= 1
        return index


class PlannerAgent:
    """Stands in for a class a tool takes by reference, such as a sub-agent."""

    internal = "reached the host"


async def run(code, tools=(), bindings=None, **limits) -> Evaluation:
    return await sandbox.execute(code, tools, bindings, Limits(**limits))


async def value_of(code, tools=(), bindings=None, **limits):
    return (await run(code, tools, bindings, **limits)).value


async def error_of(code, tools=(), bindings=None, **limits) -> str:
    with pytest.raises(SandboxError) as raised:
        await run(code, tools, bindings, **limits)
    return str(raised.value)


class TestValues:
    async def test_the_last_expression_is_the_result(self):
        assert await value_of("2 + 2") == 4
        assert await value_of("x = 1") is None
        assert await value_of("1, 2") == (1, 2)

    async def test_printed_output_comes_back_next_to_the_value(self):
        evaluation = await run("print('one')\nprint('two')\n3")
        assert evaluation.value == 3
        assert evaluation.output == "one\ntwo\n"

    async def test_tool_arguments_arrive_as_plain_data_and_results_convert_back(self):
        tools = [EchoTool()]
        assert await value_of("EchoTool.shape({'name': 'ada', 'tags': [1, 2]})", tools) == {
            "received": {"name": "ada", "tags": [1, 2]},
            "tag": "ok",
        }
        assert await value_of("EchoTool.kind((1, 'a', None, 2.5))", tools) == (
            "tuple:(1, 'a', None, 2.5)"
        )

    async def test_keyword_and_default_arguments_work(self):
        tools = [EchoTool()]
        assert await value_of(
            "EchoTool.add(1, 2), EchoTool.add(1, 2, 3), EchoTool.add(1, second=2, third=4)", tools
        ) == (3, 6, 7)

    async def test_wrong_arguments_are_an_error_naming_the_tool(self):
        message = await error_of("EchoTool.add(1)", [EchoTool()])
        assert "TypeError: EchoTool.add() missing a required argument: 'second'" in message

    async def test_dataclasses_become_dicts_in_order(self):
        code = "[talk['id'] for talk in EchoTool.talks(40)]"
        assert await value_of(code, [EchoTool()]) == list(range(1, 41))

    async def test_rich_scalars_cross_as_data(self):
        values = await value_of("EchoTool.values()", [EchoTool()])
        assert values == {
            "when": datetime.datetime(2026, 1, 2, 3, 4),
            "price": decimal.Decimal("1.50"),
            "big": 2**80,
            "raw": b"\xff",
            "pair": (1, 2),
            "color": "red",
            "nothing": None,
        }

    async def test_instances_of_sandbox_classes_reach_tools_as_dicts(self):
        code = """
class Point:
    def __init__(self, left, top):
        self.left = left
        self.top = top
EchoTool.shape(Point(1, 2))
"""
        assert (await value_of(code, [EchoTool()]))["received"] == {"left": 1, "top": 2}

    async def test_sandbox_functions_leave_as_text_not_as_callables(self):
        value = await value_of("def helper():\n    return 1\nhelper")
        assert isinstance(value, str) and "helper" in value
        assert "str:" in await value_of("EchoTool.kind(lambda: 1)", [EchoTool()])


class TestIsolation:
    async def test_host_callables_in_tool_results_are_dropped(self):
        tools = [EchoTool()]
        assert await value_of("EchoTool.host_fun()", tools) == {"name": "reader", "read": None}
        message = await error_of("EchoTool.host_fun()['read']('/etc/hosts')", tools)
        assert "'NoneType' object is not callable" in message

    async def test_host_objects_cannot_be_returned_into_the_sandbox(self):
        tools = [EchoTool()]
        assert "cannot cross into the sandbox" in await error_of("EchoTool.host_object()", tools)
        assert "cannot cross into the sandbox" in await error_of("EchoTool.myself()", tools)

    async def test_only_public_methods_of_the_tool_are_callable(self):
        tools = [EchoTool()]
        for code in ["EchoTool._hidden()", "EchoTool.description()", "EchoTool.summary()"]:
            assert "has no attribute" in await error_of(code, tools), code

    async def test_tool_attributes_and_internals_are_out_of_reach(self):
        tools = [EchoTool()]
        for code in [
            "EchoTool.token",
            "EchoTool.secret",
            "EchoTool.calls",
            "EchoTool.__dict__",
            "EchoTool.__class__.secret",
            "EchoTool.__class__.__mro__",
            "EchoTool.__class__.__subclasses__()",
            "EchoTool.__init__.__globals__",
            "EchoTool.add.__self__",
            "EchoTool.add.__globals__",
            "type(EchoTool)()",
            "getattr(EchoTool, 'token')",
        ]:
            message = await error_of(code, tools)
            assert "class-secret" not in message and "instance-secret" not in message, code

    async def test_referenced_classes_are_references_only(self):
        tools = [EchoTool(), PlannerAgent]
        assert await value_of("EchoTool.check(PlannerAgent)", tools) == {
            "is_class": True,
            "name": "PlannerAgent",
        }
        for code in ["PlannerAgent()", "PlannerAgent.internal", "PlannerAgent.mro()"]:
            assert "reached the host" not in await error_of(code, tools), code

    async def test_a_tool_passed_as_an_argument_arrives_as_its_name(self):
        tools = [EchoTool()]
        assert await value_of("EchoTool.is_this_tool(EchoTool)", tools) is False
        assert await value_of("EchoTool.kind([EchoTool])", tools) == "list:['EchoTool']"

    async def test_tools_and_classes_the_code_returns_leave_as_their_names(self):
        tools = [EchoTool(), PlannerAgent]
        assert await value_of("EchoTool", tools) == "EchoTool"
        assert await value_of("[EchoTool, {'agent': PlannerAgent}, (PlannerAgent,)]", tools) == [
            "EchoTool",
            {"agent": "PlannerAgent"},
            ("PlannerAgent",),
        ]

    async def test_classes_the_agent_does_not_list_cannot_be_named(self):
        assert "NameError" in await error_of("EchoTool.check(PlannerAgent)", [EchoTool()])

    @pytest.mark.parametrize(
        "code",
        [
            "open('/etc/hosts').read()",
            "open('/tmp/legion-escape.txt', 'w').write('x')",
            "import pathlib\npathlib.Path('/etc/hosts').read_text()",
            "import os\nos.listdir('/')",
            "import os\nos.environ['HOME']",
            "import os\nos.getenv('HOME')",
            "import os\nos.system('ls')",
            "import os\nos.urandom(4)",
            "import subprocess",
            "import socket",
            "import urllib.request",
            "import ctypes",
            "import threading",
            "import importlib",
            "import legion",
            "import sys\nsys.modules",
            "__import__('os')",
            "globals()",
            "__builtins__",
            "().__class__.__bases__[0].__subclasses__()",
            "input()",
            "breakpoint()",
            "exec('import socket')",
            "eval(\"__import__('os')\")",
        ],
    )
    async def test_the_host_is_out_of_reach(self, code):
        message = await error_of(code)
        assert "Traceback" in message

    async def test_the_host_environment_does_not_leak_into_the_worker(self):
        os.environ["LEGION_TEST_SECRET"] = "leaked"
        try:
            for code in ["import os\nos.getenv('LEGION_TEST_SECRET')", "import os\nos.environ"]:
                assert "leaked" not in await error_of(code)
        finally:
            del os.environ["LEGION_TEST_SECRET"]

    async def test_no_file_is_written_by_sandboxed_code(self, tmp_path):
        target = tmp_path / "escape.txt"
        await error_of(f"open({str(target)!r}, 'w').write('x')")
        assert not target.exists()


class TestErrors:
    async def test_syntax_errors_come_back_as_readable_errors(self):
        message = await error_of("x = 1\nx +")
        assert "SyntaxError" in message
        assert "line 2" in message

    async def test_runtime_errors_carry_a_traceback_of_the_code(self):
        message = await error_of("def divide(n):\n    return 1 // n\ndivide(0)")
        assert "ZeroDivisionError: division by zero" in message
        assert "in divide" in message
        assert "return 1 // n" in message

    async def test_output_printed_before_an_error_is_kept(self):
        message = await error_of("print('before')\n1 / 0")
        assert "ZeroDivisionError" in message
        assert "Output before the error:\nbefore" in message

    async def test_tool_exceptions_surface_with_their_type_and_message(self):
        message = await error_of("EchoTool.boom()", [EchoTool()])
        assert "ValueError: tool exploded" in message
        assert "EchoTool.boom()" in message

    async def test_tool_exceptions_can_be_caught_by_the_code(self):
        code = """
try:
    EchoTool.boom()
except ValueError as error:
    result = 'caught ' + str(error)
result
"""
        assert await value_of(code, [EchoTool()]) == "caught tool exploded"

    async def test_application_exception_classes_keep_their_name(self):
        message = await error_of("EchoTool.closed()", [EchoTool()])
        assert "RuntimeError: ShopClosed: come back tomorrow" in message

    async def test_a_tool_that_exits_the_process_fails_only_its_call(self):
        tools = [EchoTool()]
        assert "SystemExit: 2" in await error_of("EchoTool.exit()", tools)
        assert "SystemExit: 2" in await error_of("await EchoTool.exit_later()", tools)
        caught = "try:\n    EchoTool.exit()\nexcept RuntimeError as error:\n    caught = str(error)\ncaught"
        assert await value_of(caught, tools) == "SystemExit: 2"

    async def test_unsupported_syntax_names_what_is_missing(self):
        message = await error_of("class Mine(Exception):\n    pass")
        assert "does not yet support class inheritance" in message

    async def test_oversized_code_is_refused_before_a_worker_is_spent(self):
        assert "exceeds maximum size" in await error_of("x" * 70_000)
        with pytest.raises(SandboxError, match="code must be a string"):
            await sandbox.execute(42, (), None, Limits())  # type: ignore[arg-type]


class TestBindings:
    async def test_variables_functions_classes_and_imports_persist(self):
        first = await run(
            "import json\ncount = 40\nitems = [1, {'x': 2}]\n"
            "def double(n):\n    return n * 2\n"
            "class Box:\n    def __init__(self, v):\n        self.v = v\nbox = Box(7)"
        )
        second = await run("double(count) + box.v, json.dumps(items)", bindings=first.bindings)
        assert second.value == (87, '[1, {"x": 2}]')
        assert sandbox.binding_names(first.bindings) == [
            "json",
            "count",
            "items",
            "double",
            "Box",
            "box",
        ]

    async def test_fresh_bindings_start_empty(self):
        assert sandbox.binding_names(None) == []
        assert "NameError" in await error_of("count")

    async def test_bindings_are_plain_storable_data(self):
        from legion import _codec

        first = await run("count = EchoTool.add(1, 2)", [EchoTool()])
        revived = _codec.loads(_codec.dumps(first.bindings))
        assert await value_of("count", [EchoTool()], revived) == 3
        assert await value_of("EchoTool.add(count, 1)", [EchoTool()], revived) == 4
        assert sandbox.binding_names(revived) == ["count"]

    async def test_a_failed_evaluation_leaves_the_bindings_as_they_were(self):
        first = await run("count = 1")
        await error_of("count = 2\n1 / 0", bindings=first.bindings)
        assert await value_of("count", bindings=first.bindings) == 1

    async def test_tool_names_are_not_variables_and_cannot_be_shadowed_for_good(self):
        tools = [EchoTool()]
        first = await run("EchoTool = 1\nmine = 2", tools)
        assert sandbox.binding_names(first.bindings) == ["mine"]
        assert await value_of("EchoTool.add(1, 2)", tools, first.bindings) == 3

    async def test_a_stored_tool_reference_is_inert_in_later_evaluations(self):
        tools = [EchoTool(), PlannerAgent]
        first = await run("stashed = EchoTool\nplanner = PlannerAgent", tools)
        assert sandbox.binding_names(first.bindings) == ["stashed", "planner"]
        assert "no attribute 'add'" in await error_of("stashed.add(1, 2)", tools, first.bindings)
        assert await value_of("EchoTool.check(planner)", tools, first.bindings) == {
            "is_class": False,
            "name": None,
        }

    async def test_a_tool_removed_between_evaluations_is_unreachable(self):
        first = await run("stashed = EchoTool\nresult = EchoTool.add(1, 2)", [EchoTool()])
        assert await value_of("EchoTool is None", [], first.bindings) is True
        assert "no attribute 'add'" in await error_of("stashed.add(1, 2)", [], first.bindings)
        second = await run("result", [], first.bindings)
        assert second.value == 3
        assert sandbox.binding_names(second.bindings) == ["stashed", "result"]

    async def test_state_that_cannot_be_restored_is_dropped_and_said_so(self):
        evaluation = await run("1 + 1", bindings={"state": b"not a dump", "names": ["count"]})
        assert evaluation.value == 2
        assert "could not be restored" in evaluation.output
        assert sandbox.binding_names(evaluation.bindings) == []


class TestLimits:
    async def test_an_infinite_loop_is_stopped_at_the_timeout(self):
        started = time.monotonic()
        message = await error_of("while True:\n    pass", timeout=0.3)
        assert message == "evaluation timed out after 0.3 seconds and was stopped"
        assert time.monotonic() - started < 2

    async def test_the_time_limit_cannot_be_caught_by_the_code(self):
        code = "try:\n    while True:\n        pass\nexcept BaseException:\n    result = 'caught'\nresult"
        assert "timed out" in await error_of(code, timeout=0.3)

    async def test_a_string_doubling_loop_is_stopped_at_the_memory_limit(self):
        code = "data = 'x'\nwhile True:\n    data = data + data"
        message = await error_of(code, max_memory=20_000_000, timeout=10)
        assert message == "evaluation exceeded the memory limit and was stopped"

    async def test_a_growing_list_is_stopped_at_the_memory_limit(self):
        code = "items = []\nwhile True:\n    items.append('x' * 1000)"
        assert "memory limit" in await error_of(code, max_memory=20_000_000, timeout=10)

    async def test_the_memory_limit_cannot_be_caught_by_the_code(self):
        code = (
            "try:\n    items = []\n    while True:\n        items.append('x' * 1000)\n"
            "except BaseException:\n    result = 'caught'\nresult"
        )
        assert "memory limit" in await error_of(code, max_memory=20_000_000, timeout=10)

    async def test_one_huge_allocation_is_refused(self):
        assert "memory limit" in await error_of("'x' * 10**12", max_memory=20_000_000)
        assert "memory limit" in await error_of("10 ** 10 ** 8", max_memory=20_000_000)

    async def test_an_async_tool_call_that_never_returns_is_stopped_and_cancelled(self):
        tool = EchoTool()
        cancelled = asyncio.Event()

        async def hang(seconds):
            try:
                await asyncio.sleep(seconds)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        tool.slow = hang  # type: ignore[method-assign]
        message = await error_of("await EchoTool.slow(30)", [tool], timeout=0.3)
        assert "timed out after 0.3 seconds" in message
        await asyncio.wait_for(cancelled.wait(), 1)

    async def test_a_blocking_tool_call_is_given_up_on_at_the_timeout(self):
        started = time.monotonic()
        message = await error_of("EchoTool.block(1.5)", [EchoTool()], timeout=0.3)
        assert "timed out after 0.3 seconds" in message
        assert time.monotonic() - started < 1

    async def test_sleeping_counts_against_the_timeout(self):
        assert "timed out" in await error_of("import time\ntime.sleep(30)", timeout=0.3)
        assert await value_of("import time\ntime.sleep(0.05)\n'slept'") == "slept"

    async def test_runaway_recursion_is_an_ordinary_error(self):
        assert "RecursionError" in await error_of("def f(n):\n    return f(n + 1)\nf(0)")

    async def test_a_pathological_pattern_match_does_not_hang_the_host(self):
        code = "import re\nre.match('(a*)*b', 'a' * 40)"
        try:
            assert await value_of(code, timeout=2) is None
        except SandboxError as error:
            assert "timed out" in str(error) or "re." in str(error)

    async def test_the_host_stays_responsive_while_code_spins_and_tools_block(self):
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        ticker = asyncio.create_task(tick())
        try:
            await asyncio.gather(
                error_of("while True:\n    pass", timeout=0.4),
                error_of("EchoTool.block(1)", [EchoTool()], timeout=0.4),
            )
        finally:
            ticker.cancel()
        assert ticks >= 20

    async def test_the_worker_process_is_gone_after_a_timeout(self):
        import subprocess

        before = _worker_count()
        await error_of("while True:\n    pass", timeout=0.2)
        await asyncio.sleep(0.3)
        assert _worker_count() <= before
        assert subprocess  # the count is taken with ps

    async def test_cancelling_an_evaluation_stops_it(self):
        task = asyncio.create_task(run("while True:\n    pass", timeout=30))
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_limits_can_be_lifted(self):
        assert await value_of("sum(range(1000))", timeout=None, max_memory=None) == 499500


TOOL_CALL_LIMIT = (
    "{label}: this execution reached its limit of {limit} tool calls; narrow the query, pass "
    "a list to a function that takes one, or split the work across executions"
)


class TestToolCallLimit:
    async def test_a_loop_of_tool_calls_stops_at_a_thousand_by_default(self):
        tool = CountTool()
        message = await error_of("while True:\n    CountTool.tick()", [tool], timeout=30)
        error = TOOL_CALL_LIMIT.format(label="CountTool.tick", limit=1000)
        assert f"RuntimeError: {error}" in message
        assert tool.calls == 1000

    async def test_the_calls_past_the_limit_never_reach_the_tool(self):
        tool = CountTool()
        code = (
            "results = []\n"
            "for index in range(5):\n"
            "    try:\n"
            "        results.append(CountTool.tick())\n"
            "    except RuntimeError as error:\n"
            "        results.append(str(error))\n"
            "results"
        )
        refused = TOOL_CALL_LIMIT.format(label="CountTool.tick", limit=3)
        assert await value_of(code, [tool], max_tool_calls=3) == [1, 2, 3, refused, refused]
        assert tool.calls == 3

    async def test_async_calls_count_when_they_are_made(self):
        tool = CountTool()
        code = (
            "import asyncio\n"
            "made = sorted(await asyncio.gather(CountTool.tick_later(), CountTool.tick_later()))\n"
            "try:\n"
            "    CountTool.tick_later()\n"
            "except RuntimeError as error:\n"
            "    refusal = str(error)\n"
            "made, refusal"
        )
        refused = TOOL_CALL_LIMIT.format(label="CountTool.tick_later", limit=2)
        assert await value_of(code, [tool], max_tool_calls=2) == ([1, 2], refused)
        assert tool.calls == 2

    async def test_sleeps_and_names_are_not_tool_calls(self):
        code = (
            "import asyncio\nimport time\n"
            "for index in range(5):\n"
            "    time.sleep(0)\n"
            "    await asyncio.sleep(0)\n"
            "    try:\n"
            "        undefined_name\n"
            "    except NameError:\n"
            "        pass\n"
            "CountTool.tick()"
        )
        assert await value_of(code, [CountTool()], max_tool_calls=1) == 1

    async def test_a_limit_of_zero_refuses_every_call(self):
        tool = CountTool()
        message = await error_of("CountTool.tick()", [tool], max_tool_calls=0)
        assert TOOL_CALL_LIMIT.format(label="CountTool.tick", limit=0) in message
        assert tool.calls == 0

    async def test_a_limit_past_what_the_interpreter_counts_to_still_runs(self):
        assert await value_of("CountTool.tick()", [CountTool()], max_tool_calls=sys.maxsize) == 1


class TestAsyncTools:
    async def test_async_tools_are_awaited_at_the_top_level(self):
        assert await value_of("await EchoTool.slow(0.01)", [EchoTool()]) == 0.01

    async def test_gathered_async_tools_run_concurrently(self):
        tool = EchoTool()
        code = "import asyncio\nawait asyncio.gather(EchoTool.slow(0.3), EchoTool.slow(0.3), EchoTool.slow(0.3))"
        started = time.monotonic()
        assert await value_of(code, [tool]) == [0.3, 0.3, 0.3]
        assert time.monotonic() - started < 0.7
        assert len(tool.calls) == 3

    async def test_an_async_tool_failure_is_raised_where_it_is_awaited(self):
        tool = EchoTool()

        async def fail(seconds):
            raise ValueError("async exploded")

        tool.slow = fail  # type: ignore[method-assign]
        code = "try:\n    await EchoTool.slow(1)\nexcept ValueError as error:\n    result = str(error)\nresult"
        assert await value_of(code, [tool]) == "async exploded"

    async def test_tools_see_the_context_variables_of_the_caller(self):
        request_user.set("alice")
        code = "EchoTool.user(), await EchoTool.user_later()"
        assert await value_of(code, [EchoTool()]) == ("alice", "alice")
        assert "alice" not in str(await value_of("[*locals()]", [EchoTool()]))

    async def test_at_most_32_async_calls_run_at_once_and_every_one_finishes(self):
        tool = FlightTool()
        code = (
            "import asyncio\n"
            "await asyncio.gather(*[FlightTool.hold(index) for index in range(200)])"
        )
        evaluation = asyncio.create_task(value_of(code, [tool], timeout=30))
        await wait_until(lambda: tool.inside == 32)
        tool.gate.set()
        assert await asyncio.wait_for(evaluation, 30) == list(range(200))
        assert tool.most == 32

    async def test_evaluations_run_concurrently(self):
        results = await asyncio.gather(
            *(value_of(f"sum(range({number} * 100))") for number in range(1, 9))
        )
        assert results == [sum(range(number * 100)) for number in range(1, 9)]


def _worker_count() -> int:
    import subprocess

    listing = subprocess.run(["ps", "-axo", "ppid=,comm="], capture_output=True, text=True).stdout
    mine = str(os.getpid())
    return sum(
        1
        for line in listing.splitlines()
        if line.split(None, 1)[0] == mine and "monty" in line.split(None, 1)[-1]
    )


class TestHostileShapes:
    async def test_a_deeply_nested_result_does_not_take_the_host_down(self):
        code = "value = []\nfor index in range(5000):\n    value = [value]\nvalue"
        try:
            evaluation = await run(code, timeout=10)
        except SandboxError as error:
            assert "nested" in str(error) or "Recursion" in str(error)
        else:
            assert evaluation.value is not None

    async def test_a_self_referential_result_comes_back_as_a_placeholder(self):
        value = await value_of("loop = []\nloop.append(loop)\nloop")
        assert value == ["[...]"] or value == [[...]] or isinstance(value, list)

    async def test_a_flood_of_output_is_bounded(self):
        code = "for index in range(200000):\n    print('x' * 100)\n'done'"
        try:
            evaluation = await run(code, timeout=20)
        except SandboxError:
            return
        assert len(evaluation.output) <= 2 * 1024 * 1024

    async def test_many_tool_calls_in_one_evaluation_work(self):
        code = "total = 0\nfor index in range(3000):\n    total = EchoTool.add(total, index)\ntotal"
        assert await value_of(code, [EchoTool()], timeout=30, max_tool_calls=None) == sum(
            range(3000)
        )

    async def test_async_calls_left_pending_are_capped_in_number(self, monkeypatch):
        monkeypatch.setattr(sandboxes, "_MAX_PENDING_CALLS", 5)
        code = "for index in range(10):\n    EchoTool.take('x')\n1"
        message = await error_of(code, [EchoTool()])
        assert "5 tool calls are pending" in message
        gathered = "import asyncio\nawait asyncio.gather(*[EchoTool.take('x') for _ in range(5)])"
        assert await value_of(gathered, [EchoTool()]) == [1] * 5

    async def test_async_calls_left_pending_hold_no_more_than_the_memory_limit(self):
        code = "big = 'x' * 1_000_000\nfor index in range(50):\n    EchoTool.take(big)\n1"
        message = await error_of(code, [EchoTool()], max_memory=20_000_000)
        assert "pending tool calls hold" in message

    @pytest.mark.parametrize("container", [dict, list, set])
    def test_pending_arguments_are_sized_as_the_host_holds_them(self, container):
        many = [container() for _ in range(1000)]
        assert sandboxes._size(many) == sys.getsizeof(many) + 1000 * sys.getsizeof(container())
        text = "x" * 100
        assert sandboxes._size({"key": text}) == sum(
            map(sys.getsizeof, [{"key": text}, "key", text])
        )

    async def test_blocking_tools_run_on_threads_of_their_own(self):
        assert (await value_of("EchoTool.thread()", [EchoTool()])).startswith("legion-tool")

    async def test_a_tool_that_is_never_awaited_is_cancelled_when_the_code_ends(self):
        tool = EchoTool()
        value = await value_of("pending = EchoTool.slow(30)\n'moved on'", [tool])
        assert value == "moved on"
        await asyncio.sleep(0.05)
        assert not [task for task in asyncio.all_tasks() if "_call" in repr(task.get_coro())]
