"""The text a model reads about an agent."""

from __future__ import annotations

import pprint

import legion
from legion import Agent, AgentTool, Config, Tool, prompt
from legion.evaluation import format_error, format_result
from legion.sandbox import Evaluation, PythonSandbox
from legion.tools.help import HELP
from tests.support import MathAgent, MathTool, NoToolAgent


class PostsTool(Tool):
    """Tool for fetching posts."""

    def fetch_posts(self, term, limit=10):
        "Posts that contain the search term."
        return []


class PostsAgent(Agent):
    """An agent that fetches and summarizes posts about a given topic.

    Second paragraph of the job description.
    """

    tools = [PostsTool]


class DelegatingAgent(Agent):
    """Agent that delegates work."""

    tools = [AgentTool(agents=[PostsAgent])]


class StructuredAgent(Agent):
    """Agent with a structured result."""

    output_schema = {"type": "object", "properties": {"summary": {"type": "string"}}}


def system_prompt(agent_class, mode="executor", **config):
    tools = (*legion.agent.resolve_tools(agent_class), HELP)
    return prompt.system_prompt(agent_class, Config(**config), tools, mode=mode)


class TestExecutorPrompt:
    def test_carries_the_docstring_as_the_job_description(self):
        text = system_prompt(PostsAgent)
        assert "An agent that fetches and summarizes posts about a given topic." in text
        assert "Second paragraph of the job description." in text
        assert text == text.strip()

    def test_names_the_language_and_its_rules(self):
        text = system_prompt(MathAgent)
        assert "writing and executing Python code" in text
        assert "**Constraints:**" in text
        assert PythonSandbox.constraints in text
        assert "class inheritance" in text and "`yield`" in text and "`del`" in text
        assert "await asyncio.gather" in text

    def test_embeds_tool_source_by_default(self):
        text = system_prompt(PostsAgent)
        assert "## Available Tools" in text
        assert "### PostsTool\n\n````python\nclass PostsTool(Tool):" in text
        assert "def fetch_posts(self, term, limit=10):" in text
        assert "### Help" not in text and "Help.help" not in text

    def test_embeds_a_written_description_in_place_of_the_source(self):
        text = system_prompt(MathAgent)
        assert "### MathTool\n\n````\nMathTool - performs math operations" in text
        assert "class MathTool" not in text

    def test_has_no_tools_section_without_tools(self):
        assert "## Available Tools" not in system_prompt(NoToolAgent)

    def test_describes_the_actions_the_agent_may_take(self):
        text = system_prompt(MathAgent)
        assert '`"eval_and_continue"`, `"eval_and_complete"`, `"return"`, `"done"`' in text
        assert "plain text shown to the user, no JSON wrapping" in text
        assert "structured result" in system_prompt(StructuredAgent)
        assert "**Finishing actions end your run.**" in text

    def test_says_how_long_variables_live(self):
        assert "within the same turn" in system_prompt(MathAgent)
        assert "Variables also persist across turns" in system_prompt(
            MathAgent, binding_scope="conversation"
        )
        assert "**Variables do not persist.**" in system_prompt(
            MathAgent, binding_scope="iteration"
        )

    def test_agent_tool_is_documented_in_python(self):
        text = system_prompt(DelegatingAgent)
        assert (
            "- `PostsAgent` - An agent that fetches and summarizes posts about a given topic."
            in text
        )
        assert 'answer = await AgentTool.call(SomeAgent, "Summarize' in text
        assert "await AgentTool.parallel([" in text

    def test_on_demand_lists_tools_by_summary_and_points_at_help(self):
        text = system_prompt(MathAgent, tool_docs="on_demand")
        assert "- `MathTool` - This is math tool docstring." in text
        assert "- `Help` - Lists the tools available" in text
        assert "performs math operations" not in text and "random_add" not in text
        assert "Help.help(Name)" in text and "Help.help()" in text
        assert "Examine the tool source code below" not in text
        assert "**Constraints:**" in text and "An agent that does math." in text

    def test_explicit_inline_is_the_default(self):
        assert system_prompt(MathAgent, tool_docs="inline") == system_prompt(MathAgent)


class TestMcpPrompt:
    def test_defaults_to_on_demand_and_leaves_the_rules_to_repl(self):
        text = system_prompt(MathAgent, mode="mcp")
        assert "running it with the `repl` tool" in text
        assert "The `repl` tool description has the Python rules." in text
        assert "- `MathTool` - This is math tool docstring." in text
        assert "call `help` with its name" in text
        assert "**Constraints:**" not in text and "performs math operations" not in text
        assert "action" not in text

    def test_inline_embeds_the_tools_and_the_rules(self):
        text = system_prompt(MathAgent, mode="mcp", tool_docs="inline")
        assert "### MathTool" in text and "**Constraints:**" in text
        assert "`help`" not in text

    def test_says_how_long_variables_live(self):
        assert "available in later `repl` calls" in system_prompt(MathAgent, mode="mcp")
        assert "Each `repl` call starts with a clean slate" in system_prompt(
            MathAgent, mode="mcp", binding_scope="iteration"
        )

    def test_ignores_a_hand_written_system_prompt(self):
        class CustomAgent(Agent):
            """Agent with a hand-written prompt."""

            system_prompt = "Do exactly as I say."

        assert system_prompt(CustomAgent) == "Do exactly as I say."
        text = system_prompt(CustomAgent, mode="mcp")
        assert "Agent with a hand-written prompt." in text and "Do exactly" not in text


class TestFormatting:
    async def formatted(self, value, names=(), output="", **config):
        agent = await legion.start(MathAgent, **config)
        bindings = {"state": b"", "names": list(names)}
        return format_result(Evaluation(value, bindings, output), bindings, agent)

    async def test_shows_the_value_the_output_and_the_variables(self):
        text = await self.formatted({"a": 1}, ["x", "y"], "printed\n")
        assert text.startswith("Code executed successfully. Result:\n```\n{'a': 1}\n```\n")
        assert "Output:\n```\nprinted\n```" in text
        assert text.endswith("Available variables: `x`, `y`")

    async def test_omits_what_is_empty(self):
        text = await self.formatted(42)
        assert "Available variables" not in text and "Output:" not in text

    async def test_long_values_are_laid_out_over_lines(self):
        text = await self.formatted(
            [{"id": index, "title": f"Talk {index}"} for index in range(20)]
        )
        assert "\n {'id': 1, 'title': 'Talk 1'},\n" in text

    async def test_the_value_and_the_variables_are_truncated(self):
        text = await self.formatted("a" * 500, max_message_length=50)
        assert "[... cut at 50 bytes; the value is larger ...]" in text and "a" * 100 not in text
        text = await self.formatted(
            1, [f"variable_{index}" for index in range(1000)], max_message_length=200
        )
        assert "Available variables: `variable_0`" in text and "[... truncated" in text
        assert len(text) < 600

    async def test_a_huge_value_is_cut_without_being_shown_whole(self):
        shown = []

        class Counted:
            def __repr__(self):
                shown.append(self)
                return "item"

        text = await self.formatted([Counted()] * 1_000_000, max_message_length=1_000)
        assert "[item, item," in text and "[... cut at 1000 bytes; the value is larger ...]" in text
        assert len(shown) < 1_000

    async def test_a_value_cut_as_it_is_written_says_where_not_how_much(self):
        text = await self.formatted(list(range(1_500_000)), max_message_length=40_000)
        assert "[... cut at 40000 bytes; the value is larger ...]" in text
        assert "truncated" not in text
        assert len(text.split("```")[1].split("\n\n[...")[0].encode()) <= 40_001

    async def test_a_value_laid_out_past_the_limit_says_how_much_was_dropped(self):
        value = [{"id": index, "title": f"Talk {index}"} for index in range(20)]
        limit = len(repr(value)) + 10
        text = await self.formatted(value, max_message_length=limit)
        dropped = len(pprint.pformat(value, width=100).encode()) - limit
        assert f"[... truncated {dropped} bytes ...]" in text

    async def test_plain_values_are_shown_as_python_writes_them(self):
        value = {"a": (1,), "b": {2}, "c": [b"x", None, 1.5, True], "d": set(), "e": ()}
        assert repr(value) in await self.formatted(value)
        assert repr(frozenset({3})) in await self.formatted(frozenset({3}))
        cut = await self.formatted(["x" * 100_000], max_message_length=100)
        assert cut.count("x") <= 100 and "[... cut at 100 bytes" in cut

    async def test_a_long_string_is_shown_whole_under_the_limit(self):
        text = await self.formatted("a" * 10_000)
        assert "a" * 10_000 in text and "[... truncated" not in text
        assert "a" * 50_000 in await self.formatted("a" * 50_000, max_message_length=None)

    def test_errors_are_made_safe_to_send(self):
        assert format_error("nope") == "nope"
        assert format_error(ValueError("bad value")) == "bad value"
        assert format_error(KeyError()) == "KeyError"
        assert format_error("bad \udcff byte") == "bad ? byte"

    async def test_variables_past_max_bindings_bytes_fail_the_execution(self):
        agent = await legion.start(MathAgent, max_bindings_bytes=2_000)
        await agent.eval("small = 'x' * 10")
        try:
            await agent.eval("big = 'y' * 100_000")
        except legion.EvalError as error:
            assert "over the 2000 byte limit" in str(error)
            assert "keep less in variables" in str(error)
        else:
            raise AssertionError("expected the execution to fail")
        assert "False" in await agent.eval("'big' in locals()")

    async def test_the_size_check_is_skipped_under_iteration_scope(self):
        agent = await legion.start(MathAgent, max_bindings_bytes=2_000, binding_scope="iteration")
        assert "100000" in await agent.eval("big = 'y' * 100_000\nlen(big)")


def test_math_tool_is_what_the_prompt_tests_assume():
    assert MathTool().description().startswith("MathTool - performs math operations")
