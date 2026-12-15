from __future__ import annotations

from typing import Any

from ..tool import Tool


class Help(Tool):
    """Lists the tools available to this agent and describes one of them in full."""

    def help(self, tool: Any = None) -> str:
        """With no argument, one line per tool: its name and what it does. With a
        tool from that list, as in `Help.help(WeatherTool)` or
        `Help.help("WeatherTool")`, the tool's full reference: methods, arguments
        and return shapes. An unknown name returns the list instead."""
        from .. import evaluation, prompt

        tools = evaluation.scope().tools
        if tool is None:
            return prompt.tool_index(tools)
        return prompt.tool_help(tools, tool)


HELP = Help()
