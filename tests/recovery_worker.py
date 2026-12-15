"""An application process booting: it recovers the interrupted turns on a table, then exits.

Started twice at once by the Postgres tests, as two workers of one deploy.
"""

import asyncio
import sys

import asyncpg

import legion
from legion import llm
from legion.llm import Completion
from legion.postgres import PostgresStore
from tests import support  # noqa: F401 - defines ChargeAgent, which the stored row names
from tests.test_postgres import CONNECTION, DATABASE


class SlowModel:
    """Charges once, then finishes; slow enough that the two workers overlap."""

    async def generate_object(self, model, messages, schema):
        await asyncio.sleep(1)
        if messages[-1].type == "user":
            action = {"action": "eval_and_continue", "code": "ChargeTool.charge()", "result": ""}
        else:
            action = {"action": "done", "code": "", "result": ""}
        return Completion(action, {})


async def main(table: str) -> None:
    pool = await asyncpg.create_pool(database=DATABASE, min_size=1, max_size=4, **CONNECTION)
    llm.register("slow", SlowModel())
    legion.configure(model="slow:test")
    recovered = await legion.recover_interrupted([PostgresStore(pool, table=table)], scan_limit=10)
    print("recovered", recovered, flush=True)
    await pool.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
