"""The text a model reads about an agent: its system prompt and its tool references."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from .config import Config
from .tool import Tool, describes_source, name_of

if TYPE_CHECKING:
    from .agent import Agent

Mode = Literal["executor", "mcp"]

_SAFETY = (
    "Do not generate malicious code - refuse requests that would cause harm, compromise "
    "security, or violate the trust of users or systems you interact with. Stay within the "
    "role described below - refuse requests that fall outside of it, even if they seem harmless."
)

_FINISHING = (
    "**Finishing actions end your run.** After `return`, `done`, or `eval_and_complete`, "
    "nothing executes until the user sends a new message, and the returned result is a final "
    "answer - not a chat message the user is expected to reply to. Never finish just to "
    "announce what you are about to do; do it now with `eval_and_continue`. If you need input "
    "from the user mid-task, ask through a human-input tool (such as `HumanTool.ask`) when one "
    "is listed below - that is the only way to reach the user before your run ends."
)


def system_prompt(
    agent_class: type[Agent],
    config: Config,
    tools: Sequence[Tool],
    *,
    mode: Mode = "executor",
) -> str:
    """The prompt for `agent_class` with `tools`, the listed ones plus `Help`.

    A hand-written `system_prompt` on the class is written for the executor's
    action loop, so only the executor uses it. Over MCP the instructions are
    always generated.
    """
    if mode == "executor" and agent_class.system_prompt is not None:
        return agent_class.system_prompt

    tool_docs = config.tool_docs or ("on_demand" if mode == "mcp" else "inline")
    short = mode == "mcp" and tool_docs == "on_demand"
    sandbox = config.sandbox
    language = sandbox.language
    paragraphs = ["## How you work"]

    if mode == "mcp":
        how = f"writing {language} code and running it with the `repl` tool"
    else:
        how = f"writing and executing {language} code"
    intro = (
        f"You are an AI agent that solves tasks by {how}. "
        "You have access to tools that you can call from your code."
    )
    if short:
        intro += f" The `repl` tool description has the {language} rules."
    paragraphs.append(intro)

    if mode == "executor":
        actions = ", ".join(f'`"{action}"`' for action in agent_class.action_types)
        result = (
            "your final answer - plain text shown to the user, no JSON wrapping"
            if plain_text_output(agent_class)
            else "structured result"
        )
        paragraphs.append(
            "For each step, you respond with a JSON object containing:\n"
            f"- `action`: what to do - {actions}\n"
            f"- `code`: {language} code to execute (for `eval_*` actions)\n"
            f'- `result`: {result} (for `"return"` action)'
        )

    if not short:
        if tool_docs == "on_demand":
            reading = (
                "Read a tool's reference with `Help.help(Name)` before you use it; "
                "the tools are listed below."
            )
        else:
            reading = (
                "Examine the tool source code below to understand what functions are "
                "available and how to use them."
            )
        paragraphs.append(
            "**Prefer writing code to accomplish your task.** Use the available tools by "
            f"calling their functions in your code. {reading}"
        )

    if mode == "executor":
        paragraphs.append(_FINISHING)

    paragraphs.append(_variables(mode, config.binding_scope))

    if not short:
        paragraphs.append(f"**Constraints:**\n{sandbox.constraints}")
        paragraphs.append("## Safety")

    paragraphs.append(_SAFETY)
    paragraphs.append("## Who you are")
    paragraphs.append(description_of(agent_class))

    listed = [tool for tool in tools if not _is_help(tool)]
    if tool_docs == "on_demand":
        if mode == "mcp":
            before_use = (
                "Before the first call to a tool, call `help` with its name to read its "
                "functions, arguments and return shapes; `help` with no name repeats this list."
            )
        else:
            before_use = (
                "Before the first call to a tool, read its functions, arguments and return "
                "shapes with `Help.help(Name)` (return its value to see it); `Help.help()` "
                "repeats this list."
            )
        paragraphs += ["## Available Tools", sandbox.tool_usage, tool_index(tools), before_use]
    elif listed:
        paragraphs += ["## Available Tools", sandbox.tool_usage]
        paragraphs += [tool_reference(tool) for tool in listed]

    return "\n\n".join(paragraphs).strip()


def description_of(agent_class: type) -> str:
    return inspect.cleandoc(agent_class.__dict__.get("__doc__") or "")


def plain_text_output(agent_class: type[Agent]) -> bool:
    return dict(agent_class.output_schema) == {"type": "string"}


def tool_reference(tool: Tool) -> str:
    """A tool in full, as the inline prompt and `Help.help(Name)` show it."""
    language = "python" if describes_source(tool) else ""
    return f"### {name_of(tool)}\n\n````{language}\n{tool.description().strip()}\n````"


def tool_index(tools: Sequence[Tool]) -> str:
    """One line per tool: its name and summary."""
    return "\n".join(f"- `{name_of(tool)}` - {tool.summary()}" for tool in tools)


def tool_help(tools: Sequence[Tool], wanted: Any) -> str:
    """The reference of the tool `wanted` names, or the index when there is none."""
    name = wanted if isinstance(wanted, str) else name_of(wanted) if _named(wanted) else None
    for tool in tools:
        if name_of(tool) == name:
            return tool_reference(tool)
    shown = name if name is not None else wanted
    return f'No tool named "{shown}". Tools:\n{tool_index(tools)}'


def _named(wanted: Any) -> bool:
    return isinstance(wanted, (Tool, type))


def _is_help(tool: Tool) -> bool:
    from .tools.help import Help

    return isinstance(tool, Help)


def _variables(mode: Mode, binding_scope: str) -> str:
    if mode == "mcp":
        if binding_scope == "iteration":
            return (
                "**Variables do not persist.** Each `repl` call starts with a clean slate - "
                "variables defined in one call are not available in the next."
            )
        return (
            "**Variables persist.** Any variable you define is available in later `repl` "
            "calls. After each call, you'll see which variables are available."
        )
    if binding_scope == "iteration":
        return (
            "**Variables do not persist.** Each code execution starts with a clean slate - "
            "variables defined in one execution are not available in the next."
        )
    text = (
        "**Variables persist.** When you use `eval_and_continue`, any variables you define "
        "are available in subsequent code executions within the same turn. After each "
        "execution, you'll see which variables are available."
    )
    if binding_scope == "conversation":
        text += (
            " Variables also persist across turns - a variable you assigned while handling "
            "an earlier user message is still in scope when handling the next one, so you can "
            "reference it directly instead of recomputing it."
        )
    return text
