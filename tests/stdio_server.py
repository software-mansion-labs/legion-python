"""An MCP server over stdio, started as a subprocess by the MCP tests."""

import asyncio

from legion.mcp import MCPServer
from tests.support import MathAgent

if __name__ == "__main__":
    asyncio.run(MCPServer(MathAgent, name="math-stdio", version="1.0.0").run_stdio())
