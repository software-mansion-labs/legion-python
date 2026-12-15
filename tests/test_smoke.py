import legion
from tests.conftest import continue_with, reply, run_code
from tests.support import MathAgent


async def test_execute_returns_the_model_result(model):
    model.answers(reply("42"))
    assert await legion.execute(MathAgent, "what is 42?") == "42"


async def test_eval_and_continue_chains(model):
    model.answers(continue_with("x = MathTool.random_add(1, 2)"), run_code("x * 2"))
    assert await legion.execute(MathAgent, "compute") == 1966
