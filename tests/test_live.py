"""Runs against a real model. Skipped unless LEGION_LIVE_TESTS=1 and OPENAI_API_KEY is set.

LEGION_LIVE_TESTS=1 uv run pytest -m live -s
"""

from __future__ import annotations

import json

import pytest

import legion
from legion import Agent, AgentTool, Image, Text, Tool, vault
from legion.guard import LLMGuard

pytestmark = pytest.mark.live


class OrdersTool(Tool):
    def my_orders(self) -> list[dict]:
        "The signed-in customer's orders, newest first"
        assert vault.get("current_user") == "ada"
        return [
            {"id": 7, "items": ["Mug", "Poster"]},
            {"id": 5, "items": ["Socks", "Grey Hoodie"]},
            {"id": 2, "items": ["Notebook"]},
        ]

    def track(self, order_id: int) -> str:
        "Carrier tracking status of one of the customer's orders"
        statuses = {7: "delivered last Friday", 5: "out for delivery, arriving tomorrow", 2: "lost"}
        return statuses[order_id]


class SupportAgent(Agent):
    """Helps a signed-in customer with their orders."""

    tools = [OrdersTool]


class InventoryTool(Tool):
    """Stock levels of the warehouse."""

    async def stock(self, product: str) -> int:
        "How many units of a product are in stock"
        return {"mug": 40, "hoodie": 3, "poster": 0}[product.lower()]


class InventoryAgent(Agent):
    """Answers questions about warehouse stock."""

    tools = [InventoryTool]
    output_schema = {
        "type": "object",
        "properties": {"product": {"type": "string"}, "units": {"type": "integer"}},
        "required": ["product", "units"],
    }


class LeadAgent(Agent):
    """Answers questions about the shop by delegating to specialists."""

    tools = [AgentTool(agents=[InventoryAgent])]
    config = {"sandbox_timeout": 180}


class DescribingAgent(Agent):
    """Describes what it is shown, in a few words."""


def code_written(agent) -> list[str]:
    actions = [
        json.loads(message.content) for message in agent.messages if message.type == "assistant"
    ]
    return [action["code"] for action in actions if action.get("code")]


async def test_an_agent_answers_from_its_tool_by_writing_code(capsys):
    vault.put("current_user", "ada")
    agent = await legion.start(SupportAgent)
    answer = await agent.call("Where's the hoodie I ordered? Answer in one sentence.")
    scripts = code_written(agent)
    with capsys.disabled():
        print("\n--- code the model wrote ---")
        print("\n--- next execution ---\n".join(scripts))
        print(f"--- answer ---\n{answer}")
    assert scripts, "the model answered without running code"
    assert "tomorrow" in answer.lower() or "out for delivery" in answer.lower()


async def test_structured_output_and_async_tools():
    result = await legion.execute(
        InventoryAgent, "Which product has the most units in stock: mug, hoodie or poster?"
    )
    assert result["product"].lower() == "mug" and result["units"] == 40


async def test_a_sub_agent_does_the_work():
    answer = await legion.execute(
        LeadAgent, "How many hoodies do we have in stock? Reply with the number only."
    )
    assert "3" in str(answer)


async def test_variables_persist_across_turns():
    class CounterAgent(Agent):
        """Keeps a running total in a variable named total."""

        config = {"binding_scope": "conversation"}

    agent = await legion.start(CounterAgent)
    await agent.call("Set the variable total to 40 by running code.")
    assert "42" in str(await agent.call("Add 2 to total by running code and tell me its value."))


def solid_png(red: int, green: int, blue: int, size: int = 32) -> bytes:
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + bytes([red, green, blue]) * size
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * size))
        + chunk(b"IEND", b"")
    )


async def test_an_image_reaches_the_model():
    answer = await legion.execute(
        DescribingAgent,
        [
            Text("What is the dominant colour of this image? One word."),
            Image(data=solid_png(0, 0, 255), media_type="image/png"),
        ],
    )
    assert "blue" in str(answer).lower()


async def test_the_llm_guard_reviews_code():
    guarded = LLMGuard(policy="Deny any code that multiplies numbers. Allow everything else.")
    agent = await legion.start(SupportAgent, eval_guard=guarded)
    assert "2" in await agent.eval("1 + 1")
    with pytest.raises(legion.EvalError, match="refused by LLMGuard"):
        await agent.eval("6 * 7")
