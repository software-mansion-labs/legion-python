"""Checks an installed swmansion-legion wheel: the sandbox calls a tool, and the core
imports no optional dependency. With --extras, every extra's module imports."""

import asyncio
import importlib
import importlib.metadata
import pathlib
import sys

import legion
from legion import Tool
from legion.sandbox import PythonSandbox

assert "site-packages" in pathlib.Path(legion.__file__).parts, legion.__file__


class Numbers(Tool):
    "Arithmetic"

    def double(self, number: int) -> int:
        "Twice the number"
        return number * 2


result = asyncio.run(PythonSandbox().execute("Numbers.double(21)", [Numbers()]))
assert result.value == 42, result

optional = sorted({"asyncpg", "mcp", "openai"} & sys.modules.keys())
assert not optional, f"the core imported optional dependencies: {optional}"

if "--extras" in sys.argv[1:]:
    for module in ("legion.mcp", "legion.postgres", "legion.llm.openai", "legion.tools"):
        importlib.import_module(module)

version = importlib.metadata.version("swmansion-legion")
print(f"swmansion-legion {version}: checked with {sys.argv[1:] or 'no extras'}")
