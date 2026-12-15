"""The scripts Legion for Elixir's README, guides and tests show a model writing, in Python.

Each is the translation of a Lua script from Legion for Elixir, run through
the sandbox the way an agent's code runs. The README snippet is read from
README.md, so if that test fails the README needs a fix.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from legion import Tool, vault
from legion.sandbox import Limits, PythonSandbox, SandboxError

sandbox = PythonSandbox()
README = pathlib.Path(__file__).parent.parent / "README.md"


class OrdersTool(Tool):
    def my_orders(self):
        "The signed-in customer's orders, newest first"
        return vault.get("orders")

    def track(self, order_id):
        "Carrier tracking status of one of the customer's orders"
        return f"order {order_id} ships tomorrow"


class CatalogTool(Tool):
    """Searches the product catalogue by free text."""

    def search(self, query):
        "Products matching the query, with name, price and stock"
        products = [
            {"name": "Green Hoodie", "price": 60, "stock": 3},
            {"name": "Green Hoodie XL", "price": 65, "stock": 0},
            {"name": "Grey Hoodie", "price": 55, "stock": 9},
            {"name": "Mug", "price": 12, "stock": 40},
        ]
        return [product for product in products if query.lower() in product["name"].lower()]

    def talks(self):
        "Every talk in the catalog, with nested tags and speaker."
        return [
            {
                "id": index,
                "title": f"Talk {index}",
                "tags": ["python", "sandbox"],
                "speaker": {"name": f"Speaker {index}"},
            }
            for index in range(1, 301)
        ]


async def value_of(code, tools, bindings=None):
    return (await sandbox.execute(code, tools, bindings, Limits())).value


def readme_snippet() -> str:
    [snippet] = re.findall(
        r"wrote and ran this script:\n\n```python\n(.*?)```", README.read_text(), re.S
    )
    return snippet


class TestReadme:
    async def test_the_snippet_tracks_the_order_holding_a_hoodie(self):
        vault.put(
            "orders",
            [{"id": 7, "items": ["Mug"]}, {"id": 5, "items": ["Socks", "Grey Hoodie"]}],
        )
        assert await value_of(readme_snippet(), [OrdersTool()]) == "order 5 ships tomorrow"

    async def test_the_snippet_says_so_when_no_order_holds_a_hoodie(self):
        vault.put("orders", [{"id": 7, "items": ["Mug"]}])
        assert await value_of(readme_snippet(), [OrdersTool()]) == "no hoodie in recent orders"


async def test_the_mcp_guide_script_finds_green_hoodies_in_stock():
    code = """
hoodies = CatalogTool.search("hoodie")
green = []
for product in hoodies:
    if "green" in product["name"].lower() and product["stock"] > 0:
        green.append(product["name"])
green
"""
    assert await value_of(code, [CatalogTool()]) == ["Green Hoodie"]


async def test_filtering_a_large_tool_result_and_keeping_part_of_it():
    first = await sandbox.execute(
        """
talks = CatalogTool.talks()
favorites = [talk for talk in talks if talk["id"] % 3 == 0]
count = len(favorites)
talks = None
count
""",
        [CatalogTool()],
        None,
        Limits(),
    )
    assert first.value == 100
    code = '{"count": count, "first": favorites[0]["title"], "speaker": favorites[0]["speaker"]["name"]}'
    assert await value_of(code, [CatalogTool()], first.bindings) == {
        "count": 100,
        "first": "Talk 3",
        "speaker": "Speaker 3",
    }


async def test_helpers_defined_in_one_execution_work_in_the_next():
    first = await sandbox.execute(
        "def in_stock(products):\n    return [product['name'] for product in products if product['stock'] > 0]",
        [CatalogTool()],
        None,
        Limits(),
    )
    code = "in_stock(CatalogTool.search('hoodie'))"
    assert await value_of(code, [CatalogTool()], first.bindings) == ["Green Hoodie", "Grey Hoodie"]


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (
            "sorted(CatalogTool.search(''), key=lambda product: product['price'], reverse=True)[0]['name']",
            "Green Hoodie XL",
        ),
        (
            "sum(product['price'] * product['stock'] for product in CatalogTool.search('hoodie'))",
            675,
        ),
        (
            "{product['name']: product['stock'] for product in CatalogTool.search('mug')}",
            {"Mug": 40},
        ),
        ("import json\njson.loads(json.dumps(CatalogTool.search('mug')))[0]['price']", 12),
        (
            "import re\n[message for message in re.findall(r'[A-Z]\\w+', 'Green Hoodie XL')]",
            ["Green", "Hoodie", "XL"],
        ),
        (
            "from collections import Counter\nCounter(product['name'].split()[0] for product in CatalogTool.search('hoodie')).most_common(1)",
            [("Green", 2)],
        ),
        (
            "from datetime import date, timedelta\n(date(2026, 1, 30) + timedelta(days=3)).isoformat()",
            "2026-02-02",
        ),
        (
            "f\"{len(CatalogTool.search('hoodie'))} hoodies, cheapest {min(product['price'] for product in CatalogTool.search('hoodie')):.2f}\"",
            "3 hoodies, cheapest 55.00",
        ),
        (
            "names = []\nfor index, product in enumerate(CatalogTool.search('hoodie'), start=1):\n    names.append(f'{index}. {product[\"name\"]}')\n'\\n'.join(names)",
            "1. Green Hoodie\n2. Green Hoodie XL\n3. Grey Hoodie",
        ),
        (
            "def total(products):\n    return sum(product['stock'] for product in products)\ntotal(CatalogTool.search(''))",
            52,
        ),
        (
            "try:\n    CatalogTool.search(None)\nexcept Exception as error:\n    result = type(error).__name__\nresult",
            "AttributeError",
        ),
        (
            "match CatalogTool.search('mug'):\n    case [{'name': name}]:\n        result = name\n    case _:\n        result = None\nresult",
            "Mug",
        ),
    ],
)
async def test_everyday_agent_scripts_run(code, expected):
    assert await value_of(code, [CatalogTool()]) == expected


UNSUPPORTED = {
    "class inheritance": "class A:\n    pass\nclass B(A):\n    pass",
    "custom exception classes": "class ShopError(Exception):\n    pass",
    "generator functions": "def numbers():\n    yield 1\nlist(numbers())",
    "del": "data = {'a': 1}\ndel data['a']",
    "@property": "class A:\n    @property\n    def x(self):\n        return 1",
    "@staticmethod": "class A:\n    @staticmethod\n    def x():\n        return 1",
    "async with": "async with resource:\n    pass",
    "async for": "async for item in items:\n    pass",
    "wildcard imports": "from math import *",
    "__len__ on own classes": "class V:\n    def __len__(self):\n        return 1\nlen(V())",
    "super()": "class A:\n    def __init__(self):\n        super().__init__()\nA()",
    "callable()": "callable(len)",
    "dir()": "dir([])",
    "bytes from a list": "bytes([65])",
    "asyncio.create_task": "import asyncio\nasync def main():\n    asyncio.create_task(asyncio.sleep(0))\nasyncio.run(main())",
    "gather(return_exceptions=True)": "import asyncio\nawait asyncio.gather(asyncio.sleep(0), return_exceptions=True)",
    "collections.OrderedDict": "from collections import OrderedDict",
    "enum": "import enum",
    "statistics": "import statistics",
    "heapq": "import heapq",
    "uuid": "import uuid",
    "string": "import string",
    "operator": "import operator",
    "textwrap": "import textwrap",
    "contextlib": "import contextlib",
    "pprint": "import pprint",
    "urllib": "import urllib.request",
    "third-party packages": "import requests",
}


@pytest.mark.parametrize("feature", sorted(UNSUPPORTED))
async def test_what_the_interpreter_rejects_is_a_readable_error(feature):
    """Pins the list of features a model may reach for that the sandbox refuses.

    When one of these starts passing, the interpreter grew: drop it from the
    list and from the sandbox's constraints.
    """
    with pytest.raises(SandboxError) as raised:
        await sandbox.execute(UNSUPPORTED[feature], (), None, Limits(timeout=5))
    assert "Traceback" in str(raised.value)
