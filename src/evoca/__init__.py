"""Evoca: agents that live inside your application and get things done by writing code.

Give an agent some of your classes as tools. When it gets a task, the agent
reads the tools' source, writes a Python script, runs it in a sandbox where
the tools are the only way out, looks at the result and keeps going until
the task is done.

    class OrdersTool(evoca.Tool):
        def my_orders(self) -> list[dict]:
            "The signed-in customer's orders, newest first"
            ...

    class SupportAgent(evoca.Agent):
        "Helps a signed-in customer with their orders."

        tools = [OrdersTool]

    answer = await evoca.execute(SupportAgent, "Where's the hoodie I ordered?")

See `Agent` and `Tool` for what they are made of, `start` for long-lived
agents, `evoca.store` and `evoca.rate_limiter` for persistence and limits,
and `evoca.mcp` for serving an agent to MCP clients.
"""

from . import guard, llm, rate_limiter, sandbox, store, telemetry, tools, vault
from .agent import Agent, current_agent, lookup, start
from .config import Config, configure
from .errors import (
    AgentClassMismatch,
    AlreadyStarted,
    Cancelled,
    ClaimedElsewhere,
    EvalError,
    EvocaError,
    MaxIterationsReached,
    MaxRetriesReached,
    NotRecoverable,
    NotResumable,
    NotRunning,
    RateLimited,
    RateLimitExceeded,
)
from .messages import Image, Message, Text
from .rate_limiter import InMemoryRateLimiter, Policy, RateLimit, Rule
from .runs import execute, parallel, pipeline, recover, recover_interrupted, resume
from .store import InMemoryStore
from .tool import Tool
from .tools import AgentTool, HumanTool

__all__ = [
    "Agent",
    "AgentClassMismatch",
    "AgentTool",
    "AlreadyStarted",
    "Cancelled",
    "ClaimedElsewhere",
    "Config",
    "EvalError",
    "EvocaError",
    "HumanTool",
    "Image",
    "InMemoryRateLimiter",
    "InMemoryStore",
    "MaxIterationsReached",
    "MaxRetriesReached",
    "Message",
    "NotRecoverable",
    "NotResumable",
    "NotRunning",
    "Policy",
    "RateLimit",
    "RateLimitExceeded",
    "RateLimited",
    "Rule",
    "Text",
    "Tool",
    "configure",
    "current_agent",
    "execute",
    "guard",
    "llm",
    "lookup",
    "parallel",
    "pipeline",
    "rate_limiter",
    "recover",
    "recover_interrupted",
    "resume",
    "sandbox",
    "start",
    "store",
    "telemetry",
    "tools",
    "vault",
]
