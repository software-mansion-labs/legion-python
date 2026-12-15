"""Tool definitions and the tools that ship with Legion."""

from __future__ import annotations

import asyncio
import warnings

import pytest

import legion
from legion import (
    Agent,
    AgentTool,
    EvalError,
    HumanTool,
    Policy,
    RateLimit,
    RateLimitExceeded,
    Rule,
    Tool,
    prompt,
)
from legion.tool import functions
from legion.tools.help import HELP, Help
from tests.conftest import continue_with, reply, run_code
from tests.support import (
    BareTool,
    MathAgent,
    MathTool,
    RecordingStore,
    SummaryTool,
    wait_until,
)


class SourceTool(Tool):
    """Tool for fetching posts.

    More detail the summary leaves out.
    """

    limit = 10

    def fetch_posts(self, term, limit=10):
        """Fetches posts that contain the given search term."""
        # an inner comment the model can read
        return [self._shape(term)][:limit]

    async def fetch_later(self, term):
        return term

    @staticmethod
    def version():
        return "1"

    def _shape(self, term):
        return {"title": term}


class DescribedTool(Tool):
    def description(self) -> str:
        return "DescribedTool - counts things. Nothing else."

    def count(self, items):
        return len(items)


class LookupMixin:
    def find(self, name):
        """Finds a record by its name."""
        return name


class HiddenBase(Tool):
    def _connect(self):
        return "connected"


class RecordsTool(LookupMixin, HiddenBase):
    """Records of the shop."""

    def count(self):
        return 1


class TestDefinition:
    def test_methods_a_tool_inherits_are_described_with_it(self):
        assert sorted(functions(RecordsTool())) == ["count", "find"]
        source = RecordsTool().description()
        assert source.startswith("class RecordsTool(LookupMixin, HiddenBase):")
        assert "class LookupMixin:" in source and "Finds a record by its name." in source
        assert "class HiddenBase" not in source

    def test_the_description_defaults_to_the_class_source(self):
        source = SourceTool().description()
        assert source.startswith("class SourceTool(Tool):")
        assert "def fetch_posts(self, term, limit=10):" in source
        assert "# an inner comment the model can read" in source
        assert "def _shape" in source
        assert "class DescribedTool" not in source

    def test_a_class_without_source_on_disk_gets_an_outline(self):
        namespace = {"Tool": Tool}
        exec(
            'class MadeUp(Tool):\n    "Made at runtime."\n'
            '    def ping(self, times=1):\n        "Pings."\n        return times\n',
            namespace,
        )
        outline = namespace["MadeUp"]().description()
        assert outline.startswith("class MadeUp:")
        assert "def ping(self, times=1):" in outline and "Pings." in outline

    def test_only_public_methods_of_the_tool_are_callable(self):
        assert sorted(functions(SourceTool())) == ["fetch_later", "fetch_posts", "version"]
        assert sorted(functions(DescribedTool())) == ["count"]
        assert sorted(functions(HELP)) == ["help"]

    def test_a_method_cannot_take_a_name_legion_calls(self):
        with pytest.raises(TypeError, match="summary is taken as the tool's summary"):

            class Broken(Tool):
                def summary(self, period):
                    return {"total": 1}

    def test_the_summary_is_the_first_sentence_of_the_docstring(self):
        assert MathTool().summary() == "This is math tool docstring."
        assert SourceTool().summary() == "Tool for fetching posts."
        assert Tool.summary(SummaryTool()) == "Sums numbers."

    def test_the_summary_falls_back_to_a_written_description_then_the_name(self):
        assert DescribedTool().summary() == "DescribedTool - counts things."
        assert BareTool().summary() == "BareTool"

    def test_an_overriding_summary_wins(self):
        assert SummaryTool().summary() == "Custom summary."

    def test_an_agent_needs_a_docstring(self):
        for body in ("pass", '""', '"   "'):
            with pytest.raises(TypeError, match="must have a docstring"):
                exec(f"class Undocumented(Agent):\n    {body}\n", {"Agent": Agent})

    def test_two_tools_of_one_name_draw_a_warning(self):
        other_math_tool = type("MathTool", (Tool,), {})
        with pytest.warns(UserWarning, match="lists tools with the same name MathTool"):
            type(
                "ShadowAgent", (Agent,), {"__doc__": "Test.", "tools": [MathTool, other_math_tool]}
            )
        with pytest.warns(UserWarning, match="lists tools with the same name Help"):
            type("HelpAgent", (Agent,), {"__doc__": "Test.", "tools": [type("Help", (Tool,), {})]})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            type("FineAgent", (Agent,), {"__doc__": "Test.", "tools": [MathTool, SummaryTool]})

    def test_agent_defaults(self):
        assert MathAgent.output_schema == {"type": "string"}
        assert tuple(MathAgent.action_types) == (
            "eval_and_continue",
            "eval_and_complete",
            "return",
            "done",
        )
        assert Agent.tools == () and Agent.system_prompt is None


class ToolsAgent(Agent):
    """Agent with two tools."""

    tools = [MathTool, SummaryTool]


class TestHelp:
    def test_the_index_has_one_line_per_tool_and_no_source(self):
        index = prompt.tool_index([MathTool(), SummaryTool(), HELP])
        assert "- `MathTool` - This is math tool docstring." in index
        assert "- `SummaryTool` - Custom summary." in index
        assert "- `Help` - Lists the tools available" in index
        assert "random_add" not in index and "class " not in index

    def test_help_for_a_tool_is_the_block_the_inline_prompt_shows(self):
        tools = [MathTool(), HELP]
        text = prompt.tool_help(tools, "MathTool")
        assert text == prompt.tool_reference(tools[0])
        assert text in prompt.system_prompt(MathAgent, legion.Config(), tools)

    def test_help_describes_itself(self):
        text = prompt.tool_help([HELP], Help)
        assert "### Help" in text and "def help(self, tool" in text

    def test_an_unknown_name_returns_the_index(self):
        text = prompt.tool_help([MathTool(), HELP], "Nope")
        assert 'No tool named "Nope". Tools:' in text
        assert "- `MathTool` -" in text

    @pytest.mark.parametrize("tool_docs", ["inline", "on_demand"])
    async def test_generated_code_reads_a_tool_reference(self, tool_docs):
        agent = await legion.start(MathAgent, tool_docs=tool_docs)
        for code in ("Help.help(MathTool)", 'Help.help("MathTool")'):
            text = await agent.eval(code)
            assert "### MathTool" in text and "performs math operations" in text

    async def test_generated_code_lists_the_tools(self):
        agent = await legion.start(ToolsAgent, tool_docs="on_demand")
        text = await agent.eval("Help.help()")
        assert "- `MathTool` -" in text and "- `SummaryTool` -" in text and "- `Help` -" in text

    async def test_an_unknown_tool_is_named_and_the_list_returned(self):
        agent = await legion.start(MathAgent)
        text = await agent.eval('Help.help("Nope")')
        assert "No tool named" in text and "- `MathTool` -" in text

    async def test_no_help_function_takes_another_agent(self):
        agent = await legion.start(MathAgent)
        for code in ("Help.index(ToolsAgent)", "Help.tools", 'Help.help("SummaryTool")'):
            try:
                text = await agent.eval(code)
            except EvalError as error:
                text = str(error)
            assert "Custom summary." not in text, code


class TestHumanTool:
    async def ask(self, tool, *, action="eval_and_continue", question="What is your name?"):
        class AskingAgent(Agent):
            """Agent that asks a human."""

            tools = [tool]

        agent = await legion.start(AskingAgent)
        if action == "eval_and_continue":
            return await agent.eval(f"await HumanTool.ask({question!r})")
        return agent

    async def test_asks_the_handler_and_returns_the_answer(self):
        seen = []

        async def handler(question, context):
            seen.append((question, context))
            return "fake answer"

        tool = HumanTool(handler=handler)
        text = await self.ask(tool, question="tell me something")
        assert "fake answer" in text
        [(question, context)] = seen
        assert question == "tell me something"
        assert context["agent_id"] == next(iter(legion.agent._agents))

    async def test_a_plain_function_handler_works_too(self):
        assert "sync answer" in await self.ask(
            HumanTool(handler=lambda question, context: "sync answer")
        )

    async def test_raises_under_eval_and_complete_so_the_answer_is_not_discarded(self, model):
        class AskingAgent(Agent):
            """Agent that asks a human."""

            tools = [HumanTool(handler=lambda question, context: "answer")]

        model.answers(run_code("await HumanTool.ask('name?')"), reply("gave up"))
        assert await legion.execute(AskingAgent, "ask") == "gave up"
        assert "must run under eval_and_continue" in model.requests[1]["messages"][-1].content

    async def test_needs_a_handler(self):
        with pytest.raises(EvalError, match="HumanTool requires a handler"):
            await self.ask(HumanTool())

    async def test_times_out_when_nobody_answers(self):
        async def silent(question, context):
            await asyncio.sleep(30)

        with pytest.raises(EvalError, match="timed out waiting for human response after 0.05s"):
            await self.ask(HumanTool(handler=silent, timeout=0.05))

    def test_is_left_out_over_mcp(self):
        assert HumanTool.mcp is False and AgentTool.mcp is False


class ChildAgent(Agent):
    """Agent started as a sub-agent."""


class OtherAgent(Agent):
    """Agent nobody is allowed to delegate to."""


class OwnerAgent(Agent):
    """Agent that starts sub-agents."""

    tools = [AgentTool(agents=[ChildAgent])]


class SingleChildAgent(Agent):
    """Agent allowed one sub-agent at a time."""

    tools = [AgentTool(agents=[ChildAgent])]
    config = {"max_sub_agents": 1}


class ConversationOwnerAgent(Agent):
    """Agent whose sub-agent ids outlive the turn with its variables."""

    tools = [AgentTool(agents=[ChildAgent])]
    config = {"binding_scope": "conversation"}


def turn_count(messages):
    return reply(f"turn {sum(1 for message in messages if message.type == 'user')}")


def running(owner):
    return [sub_agent for sub_agent in owner.sub_agents.values() if sub_agent.running]


class TestAgentTool:
    def test_the_description_lists_the_sub_agents_and_python_usage(self):
        description = OwnerAgent.tools[0].description()
        assert "- `ChildAgent` - Agent started as a sub-agent." in description
        assert 'answer = await AgentTool.call(SomeAgent, "Summarize' in description
        assert "writer = await AgentTool.start(WriterAgent)" in description
        assert "none configured" in AgentTool().description()

    async def test_a_one_off_call_runs_a_sub_agent_and_returns_its_answer(self, model):
        def answer(messages):
            if any(message.content == "child task" for message in messages):
                return reply("child done")
            return run_code('await AgentTool.call(ChildAgent, "child task")')

        model.answers_with(answer)
        assert await legion.execute(OwnerAgent, "parent task") == "child done"

    async def test_sub_agents_inherit_the_store_and_link_to_the_parent(self, model):
        def answer(messages):
            if any(message.content == "child task" for message in messages):
                return reply("child done")
            return run_code('await AgentTool.call(ChildAgent, "child task")')

        model.answers_with(answer)
        store = RecordingStore()
        await legion.execute(OwnerAgent, "parent task", store=store)
        rows = {payload.agent_class.rsplit(".", 1)[-1]: payload for payload in await store.list(10)}
        assert rows["ChildAgent"].parent_agent_id == rows["OwnerAgent"].agent_id
        assert rows["ChildAgent"].conversation_state.messages[0].content == "child task"

    async def test_sub_agents_inherit_the_limiter_and_every_rule(self, model):
        calls = []

        class Limiter:
            async def enforce(self, agent_id, rules):
                calls.append((agent_id, [dict(rule.identity) for rule in rules]))

        model.answers_with(turn_count)
        rules = [
            Rule({"ip": "x"}, Policy(window_seconds=60, max_agents=5)),
            Rule({"ip": "x", "tenant": "acme"}, Policy(window_seconds=1, max_agents=5)),
        ]
        owner = await legion.start(OwnerAgent, rate_limit=RateLimit(limiter=Limiter(), rules=rules))
        calls.clear()
        await owner.eval('await AgentTool.call(ChildAgent, "do work")')
        identities = [{"ip": "x"}, {"ip": "x", "tenant": "acme"}]
        owner_calls = [call for call in calls if call[0] == owner.agent_id]
        child_calls = [call for call in calls if call[0] != owner.agent_id]
        assert owner_calls == [(owner.agent_id, identities)]
        assert len(child_calls) == 2 and all(call[1] == identities for call in child_calls)

    async def test_an_unlisted_agent_is_refused(self, model):
        class Lead(Agent):
            """Agent that may only use ChildAgent."""

            tools = [AgentTool(agents=[ChildAgent]), _Reference(OtherAgent)]

        agent = await legion.start(Lead)
        with pytest.raises(
            EvalError, match="agent OtherAgent is not allowed; allowed agents: ChildAgent"
        ):
            await agent.eval('await AgentTool.call(OtherAgent, "hi")')

    async def test_a_cancelled_sub_agent_raises_in_the_code_and_can_be_caught(self, model):
        model.answers_with(lambda messages: continue_with("1"))
        agent = await legion.start(OwnerAgent)
        with pytest.raises(EvalError, match="RuntimeError: MaxIterationsReached"):
            await agent.eval('await AgentTool.call(ChildAgent, "loop")')
        text = await agent.eval(
            'try:\n    await AgentTool.call(ChildAgent, "loop")\n'
            "except RuntimeError as error:\n    outcome = str(error)\noutcome"
        )
        assert "reached_max_iterations" in text

    async def test_one_sub_agent_conversation_spans_executions(self, model):
        model.answers_with(turn_count)
        owner = await legion.start(OwnerAgent)
        first = await owner.eval(
            'writer = await AgentTool.start(ChildAgent)\nawait AgentTool.call(writer, "draft")'
        )
        second = await owner.eval('await AgentTool.call(writer, "tighten")')
        assert "turn 1" in first and "turn 2" in second

    async def test_start_with_a_task_casts_it(self, model):
        model.answers_with(turn_count)
        owner = await legion.start(OwnerAgent)
        text = await owner.eval(
            'writer = await AgentTool.start(ChildAgent, "draft")\n'
            'await AgentTool.call(writer, "tighten")'
        )
        assert "turn 2" in text

    async def test_parallel_runs_listed_agents_and_returns_answers_in_order(self, model):
        model.answers_with(lambda messages: reply(messages[-1].content.upper()))
        owner = await legion.start(OwnerAgent)
        text = await owner.eval('await AgentTool.parallel([(ChildAgent, "a"), [ChildAgent, "b"]])')
        assert "['A', 'B']" in text

    async def test_a_start_past_the_cap_is_refused_and_stop_frees_a_slot(self, model):
        owner = await legion.start(OwnerAgent, max_sub_agents=2)
        await owner.eval(
            "first = await AgentTool.start(ChildAgent)\nsecond = await AgentTool.start(ChildAgent)"
        )
        with pytest.raises(EvalError, match="already runs 2 sub-agents"):
            await owner.eval("third = await AgentTool.start(ChildAgent)")
        await owner.eval("await AgentTool.stop(first)\nthird = await AgentTool.start(ChildAgent)")
        assert len(running(owner)) == 2
        with pytest.raises(EvalError, match="is not a running sub-agent"):
            await owner.eval("await AgentTool.call(first, 'hi')")

    async def test_the_cap_comes_from_the_agent_config_or_configure(self, model):
        owner = await legion.start(SingleChildAgent)
        await owner.eval("first = await AgentTool.start(ChildAgent)")
        with pytest.raises(EvalError, match="already runs 1 sub-agents"):
            await owner.eval("await AgentTool.start(ChildAgent)")

        legion.configure(max_sub_agents=0)
        owner = await legion.start(OwnerAgent)
        with pytest.raises(EvalError, match="already runs 0 sub-agents"):
            await owner.eval("await AgentTool.start(ChildAgent)")

    async def test_parallel_refuses_more_tasks_than_the_cap_before_starting_any(self, model):
        owner = await legion.start(OwnerAgent, max_sub_agents=2)
        with pytest.raises(EvalError) as raised:
            await owner.eval(
                'await AgentTool.parallel([(ChildAgent, "a"), (ChildAgent, "b"), (ChildAgent, "c")])'
            )
        assert "parallel() got 3 tasks" in str(raised.value)
        assert "max_sub_agents is 2" in str(raised.value)
        assert model.requests == []

    async def test_gathered_one_off_calls_and_parallels_share_the_cap(self, model):
        at_once = {"now": 0, "most": 0}

        async def answer(messages):
            at_once["now"] += 1
            at_once["most"] = max(at_once["most"], at_once["now"])
            try:
                await asyncio.sleep(0.05)
            finally:
                at_once["now"] -= 1
            return reply("done")

        model.answers_with(answer)
        owner = await legion.start(OwnerAgent, max_sub_agents=2)
        calls = "[AgentTool.call(ChildAgent, 'task') for _ in range(6)]"
        with pytest.raises(EvalError, match="already runs 2 sub-agents"):
            await owner.eval(f"import asyncio\nawait asyncio.gather(*{calls})")
        parallels = "[AgentTool.parallel([(ChildAgent, 'a'), (ChildAgent, 'b')]) for _ in range(3)]"
        with pytest.raises(EvalError, match="already runs 2 sub-agents"):
            await owner.eval(f"import asyncio\nawait asyncio.gather(*{parallels})")
        assert at_once["most"] <= 2

    async def test_long_lived_sub_agents_count_against_one_off_calls(self, model):
        model.answers_with(lambda messages: reply("done"))
        owner = await legion.start(SingleChildAgent)
        await owner.eval("kept = await AgentTool.start(ChildAgent)")
        with pytest.raises(EvalError, match="already runs 1 sub-agents"):
            await owner.eval("await AgentTool.call(ChildAgent, 'task')")
        await owner.eval("await AgentTool.stop(kept)")
        assert "'done'" in await owner.eval("await AgentTool.call(ChildAgent, 'task')")

    async def test_only_the_owner_reaches_a_sub_agent_which_stops_with_it_mid_turn(self, model):
        async def never(messages):
            await asyncio.sleep(30)

        model.answers_with(never)
        owner = await legion.start(OwnerAgent)
        other = await legion.start(OwnerAgent)
        await owner.eval('child = await AgentTool.start(ChildAgent, "draft")')
        [child] = running(owner)
        await wait_until(lambda: len(model.requests) == 1)

        with pytest.raises(EvalError, match="is not a running sub-agent of this agent"):
            await other.eval(f'await AgentTool.call("{child.agent_id}", "hi")')

        await owner.stop()
        await asyncio.wait_for(child.wait(), 1)
        assert not child.running

    async def test_a_turns_sub_agents_stop_when_it_ends_but_not_earlier_ones(self, model):
        model.answers(run_code("started = await AgentTool.start(ChildAgent)\nstarted"))
        owner = await legion.start(OwnerAgent)
        await owner.eval("kept = await AgentTool.start(ChildAgent)")
        [kept] = running(owner)
        started_id = await owner.call("start one")
        await wait_until(lambda: legion.lookup(started_id) is None)
        assert kept.running

    async def test_sub_agents_run_on_when_variables_outlive_the_turn(self, model):
        model.answers(run_code("started = await AgentTool.start(ChildAgent)\nstarted"))
        owner = await legion.start(ConversationOwnerAgent)
        started_id = await owner.call("start one")
        await asyncio.sleep(0.1)
        assert legion.lookup(started_id) is not None

    async def test_an_idle_sub_agent_stops_after_sub_agent_idle_timeout(self, model):
        owner = await legion.start(OwnerAgent, sub_agent_idle_timeout=0.05)
        await owner.eval("child = await AgentTool.start(ChildAgent)")
        [child] = running(owner)
        await asyncio.wait_for(child.wait(), 1)
        assert owner.sub_agents == {}

    async def test_a_sub_agent_stops_with_an_eval_stopped_at_the_timeout(self, model):
        owner = await legion.start(OwnerAgent, sandbox_timeout=0.3)
        with pytest.raises(EvalError, match="timed out"):
            await owner.eval("child = await AgentTool.start(ChildAgent)\nwhile True:\n    pass")
        await wait_until(lambda: owner.sub_agents == {})

    async def test_the_sub_agents_of_failed_code_stop_and_free_their_slots(self, model):
        owner = await legion.start(ConversationOwnerAgent, max_sub_agents=1)
        with pytest.raises(EvalError, match="ZeroDivisionError"):
            await owner.eval("lost = await AgentTool.start(ChildAgent)\n1 / 0")
        await wait_until(lambda: owner.sub_agents == {})
        await owner.eval("kept = await AgentTool.start(ChildAgent)")
        assert len(running(owner)) == 1

    async def test_the_sub_agents_of_code_whose_step_is_not_saved_stop(self, model):
        store = RecordingStore()
        owner = await legion.start(ConversationOwnerAgent, store=store, agent_id="owner")
        save = store.save

        async def save_all_but_the_step(payload):
            if payload.agent_id == "owner" and payload.conversation_state is not None:
                raise OSError("the store is down")
            await save(payload)

        store.save = save_all_but_the_step
        with pytest.raises(EvalError, match="could not be saved"):
            await owner.eval("lost = await AgentTool.start(ChildAgent)")
        await wait_until(lambda: owner.sub_agents == {})

    async def test_a_turn_stops_the_sub_agents_of_its_failed_code_and_keeps_the_rest(self, model):
        model.answers(
            continue_with("kept = await AgentTool.start(ChildAgent)"),
            continue_with("lost = await AgentTool.start(ChildAgent)\n1 / 0"),
            reply("done"),
        )
        owner = await legion.start(ConversationOwnerAgent)
        assert await owner.call("start two") == "done"
        await wait_until(lambda: len(owner.sub_agents) == 1)
        [kept_id] = owner.sub_agents
        assert kept_id in await owner.eval("kept")

    async def test_a_one_off_sub_agent_dies_with_an_eval_stopped_at_the_timeout(self, model):
        async def never(messages):
            await asyncio.sleep(30)

        model.answers_with(never)
        owner = await legion.start(OwnerAgent, sandbox_timeout=0.2)
        with pytest.raises(EvalError, match="timed out"):
            await owner.eval('await AgentTool.call(ChildAgent, "never finishes")')
        await wait_until(lambda: list(legion.agent._agents) == [owner.agent_id])

    async def test_a_rate_limited_start_raises_in_the_code_and_leaves_nothing(self, model):
        calls = []

        class OwnerOnly:
            async def enforce(self, agent_id, rules):
                calls.append((agent_id, rules))
                [rule] = rules
                if agent_id != rule.identity["owner"]:
                    raise RateLimitExceeded(
                        agent_id=agent_id,
                        identity=rule.identity,
                        policy=rule.policy,
                        usage={"agents": 2},
                        violations=["max_agents"],
                    )

        store = RecordingStore()
        policy = Policy(window_seconds=60, max_agents=1, max_running_agents=1)
        owner = await legion.start(
            OwnerAgent,
            store=store,
            agent_id="owner-limited",
            rate_limit=RateLimit(
                limiter=OwnerOnly(), rules=[Rule({"owner": "owner-limited"}, policy)]
            ),
        )
        with pytest.raises(EvalError, match="RuntimeError: RateLimited: rate limited: max_agents"):
            await owner.eval("await AgentTool.start(ChildAgent)")

        child_id, [child_rule] = calls[-1]
        assert child_id != "owner-limited"
        assert child_rule.policy.max_running_agents is None
        assert owner.sub_agents == {} and legion.lookup(child_id) is None
        assert await store.get(child_id) is None


class _Reference(Tool):
    """Makes a class nameable in generated code without allowing it anywhere."""

    def __init__(self, target):
        self._target = target

    def references(self):
        return [self._target]
