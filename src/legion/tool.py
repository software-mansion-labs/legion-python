"""Tools: the classes an agent's generated code may call."""

from __future__ import annotations

import inspect
import re
import textwrap
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

_RESERVED = ("description", "summary", "references")


class Tool:
    """Base class for tools.

    Subclass it and list the class, or a configured instance, in an agent's
    `tools`. The agent's model reads the class source and its docstrings, so
    there is no schema to keep in sync:

        class OrdersTool(Tool):
            def track(self, order_id: int) -> str:
                "Carrier tracking status of one of the customer's orders"
                return orders.tracking(current_user.get(), order_id)

    Generated code calls public methods on a global named after the class:
    `OrdersTool.track(7)`, or `await OrdersTool.track(7)` for an `async def`.
    Plain methods run on a pool of threads of Legion's own, `async` ones on
    the event loop, where the code can run several at once. Names starting with an underscore
    are shown in the source and cannot be called. Anything a method returns
    can reach the model, so keep each tool a small facade that returns plain
    data.

    When an evaluation runs out of time, an `async` method is cancelled where
    it awaits. A plain method cannot be: its thread runs on to the end, its
    result is dropped, and the model may call it again meanwhile. Until it
    returns, it keeps its evaluation's slot taken, so the evaluations after
    it may have to wait (see `legion.evaluation_slots`). Make a method that
    can block for long, or that must not run twice, `async`.

    Override `description` to hand the model a hand-written reference instead
    of the source, and `summary` for the one line that stands for the tool
    under `tool_docs="on_demand"` and over MCP. Set `mcp = False` to leave the
    tool out when the agent is served over MCP, where an outside caller writes
    the code.
    """

    mcp: ClassVar[bool] = True

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        for name in _RESERVED:
            hook = cls.__dict__.get(name)
            if hook is not None and not _takes_only_self(hook):
                raise TypeError(
                    f"{cls.__qualname__}.{name} is taken as the tool's {name}: Legion calls it "
                    "without arguments and generated code cannot call it. Rename the method."
                )

    def description(self) -> str:
        """What the model reads about the tool. Defaults to the class source."""
        return _source(type(self))

    def summary(self) -> str:
        """One sentence that stands for the tool in a tool list.

        Defaults to the first sentence of the class docstring, else of a
        hand-written `description`, else the class name.
        """
        docstring = type(self).__dict__.get("__doc__")
        sentence = _first_sentence(docstring) if docstring else None
        if sentence is None and not describes_source(self):
            sentence = _first_sentence(self.description())
        return sentence or type(self).__name__

    def references(self) -> Sequence[type]:
        """Classes generated code may pass to this tool by name, such as sub-agents."""
        return ()


def name_of(target: Any) -> str:
    """The global a tool or a referenced class goes by in generated code."""
    return target.__name__ if isinstance(target, type) else type(target).__name__


def describes_source(tool: Tool) -> bool:
    return type(tool).description is Tool.description


def functions(tool: Tool) -> dict[str, Callable[..., Any]]:
    """The methods generated code may call: public ones the tool's classes define."""
    found: dict[str, Callable[..., Any]] = {}
    for tool_class in _defining_classes(type(tool)):
        for name in _public_functions(tool_class):
            found.setdefault(name, getattr(tool, name))
    return found


def _defining_classes(tool_class: type) -> list[type]:
    """The tool's class, then each base it takes callable methods from."""
    bases = [base for base in tool_class.__mro__[1:] if base is not Tool and base is not object]
    return [tool_class, *(base for base in bases if _public_functions(base))]


def _public_functions(tool_class: type) -> list[str]:
    return [
        name
        for name, attribute in vars(tool_class).items()
        if not name.startswith("_")
        and name not in _RESERVED
        and (isinstance(attribute, (staticmethod, classmethod)) or inspect.isfunction(attribute))
    ]


def _takes_only_self(hook: Any) -> bool:
    if not inspect.isfunction(hook):
        return False
    parameters = list(inspect.signature(hook).parameters.values())[1:]
    return all(
        parameter.default is not parameter.empty
        or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        for parameter in parameters
    )


def _source(tool_class: type) -> str:
    return "\n\n".join(_class_source(each) for each in _defining_classes(tool_class))


def _class_source(tool_class: type) -> str:
    try:
        return textwrap.dedent(inspect.getsource(tool_class)).strip()
    except (OSError, TypeError):
        return _outline(tool_class)


def _outline(tool_class: type) -> str:
    """Stands in for the source of a class that has none on disk."""
    lines = [f"class {tool_class.__name__}:"]
    if tool_class.__doc__:
        lines.append(textwrap.indent(f'"""{inspect.cleandoc(tool_class.__doc__)}"""', "    "))
    for name, attribute in vars(tool_class).items():
        if name.startswith("_") or not inspect.isfunction(attribute):
            continue
        prefix = "async def" if inspect.iscoroutinefunction(attribute) else "def"
        lines.append(f"\n    {prefix} {name}{inspect.signature(attribute)}:")
        docstring = inspect.getdoc(attribute)
        if docstring:
            lines.append(textwrap.indent(f'"""{docstring}"""', "        "))
        lines.append("        ...")
    return "\n".join(lines)


def _first_sentence(text: str) -> str | None:
    paragraph = inspect.cleandoc(text).split("\n\n", 1)[0].replace("\n", " ")
    sentence = re.split(r"(?<=[.!?])\s", paragraph, maxsplit=1)[0].strip()
    return sentence or None
