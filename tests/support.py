"""Agents and tools shared by the tests."""

from __future__ import annotations

import asyncio
import time

from legion import Agent, Tool, vault


class MathTool(Tool):
    """This is math tool docstring."""

    def description(self) -> str:
        return "MathTool - performs math operations using integer arithmetic only."

    def random_add(self, number, _ignored):
        return number + 982


class SummaryTool(Tool):
    """Sums numbers. Also multiplies them when asked."""

    def summary(self) -> str:
        return "Custom summary."

    def sum(self, numbers):
        return sum(numbers)


class BareTool(Tool):
    def ping(self):
        return "pong"


class LocalTool(Tool):
    """Pings back, outside MCP only."""

    mcp = False

    def ping(self):
        return "pong"


class SlowTool(Tool):
    """A tool that takes as long as it is told."""

    def description(self) -> str:
        return "SlowTool - waits."

    async def wait(self, seconds):
        await asyncio.sleep(seconds)

    def block(self, seconds):
        time.sleep(seconds)


class VaultTool(Tool):
    """Reports what the calling request was seeded with."""

    def current_user(self):
        "The current user this code runs for."
        return vault.get("current_user")

    def token(self):
        "The token the current call carried."
        return vault.get("token")


class ChargeTool(Tool):
    """Charges an order: a side effect that must happen once."""

    def charge(self):
        print("charged", flush=True)
        return "charged"


class ChargeAgent(Agent):
    """An agent whose turn charges an order."""

    tools = [ChargeTool]


class MathAgent(Agent):
    """An agent that does math."""

    tools = [MathTool]


class NoToolAgent(Agent):
    """An agent with no tools."""


class VaultAgent(Agent):
    """Agent whose tool reports what its request was seeded with."""

    tools = [VaultTool]


class RecordingStore:
    """An in-memory store that remembers every payload it was given."""

    def __init__(self, persistence_frequency="turn"):
        from legion import InMemoryStore

        self.persistence_frequency = persistence_frequency
        self.inner = InMemoryStore()
        self.writes = []
        self.fail_saves = False
        self.on_save = None

    async def get(self, agent_id):
        return await self.inner.get(agent_id)

    async def list(self, limit):
        return await self.inner.list(limit)

    async def save(self, payload):
        if self.fail_saves:
            raise OSError("the store is down")
        self.writes.append(payload)
        await self.inner.save(payload)
        if self.on_save is not None:
            self.on_save(payload)

    def statuses(self, agent_id):
        return [
            write.status for write in self.writes if write.agent_id == agent_id and write.status
        ]

    async def state(self, agent_id):
        payload = await self.inner.get(agent_id)
        return payload.conversation_state if payload else None


async def wait_until(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition was not met in time")
        await asyncio.sleep(0.005)


class ClaimingStore(RecordingStore):
    """A recording store that claims ids as a store shared by processes does. Ids in
    `elsewhere` are held by another process; `events` records claims, releases and
    the status of every save, in order."""

    def __init__(self, persistence_frequency="turn"):
        super().__init__(persistence_frequency)
        self.held = {}
        self.elsewhere = set()
        self.events = []
        self.claim_gate = None

    async def claim(self, agent_id):
        if self.claim_gate is not None:
            await self.claim_gate.wait()
        if agent_id in self.elsewhere:
            return False
        self.held[agent_id] = self.held.get(agent_id, 0) + 1
        self.events.append("claim")
        return True

    async def release(self, agent_id):
        self.held[agent_id] -= 1
        if not self.held[agent_id]:
            del self.held[agent_id]
        self.events.append("release")

    async def save(self, payload):
        await super().save(payload)
        self.events.append(f"save {payload.status}")
