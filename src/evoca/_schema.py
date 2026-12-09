"""Checks a finishing result against the JSON Schema of an agent's `output_schema`."""

from __future__ import annotations

import reprlib
from collections.abc import Callable, Mapping
from typing import Any

_TYPES: dict[str, Callable[[Any], bool]] = {
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "null": lambda value: value is None,
    "object": lambda value: isinstance(value, Mapping),
    "array": lambda value: isinstance(value, (list, tuple)),
}


def mismatch(value: Any, schema: Mapping[str, Any]) -> str | None:
    """Where `value` first departs from `schema`, or `None` when it matches.

    Checks `type`, `enum`, `const`, `properties`, `required`,
    `additionalProperties`, `items`, `anyOf`, `oneOf` (as `anyOf`) and `$ref`s
    into the schema's `$defs`. Other keywords pass. `patternProperties` is not
    checked, so in a schema that has it, keys outside `properties` pass too,
    whatever `additionalProperties` says.
    """
    return _check(value, schema, schema, "result")


def _check(value: Any, schema: Any, root: Mapping[str, Any], path: str) -> str | None:
    if not isinstance(schema, Mapping):
        return None
    reference = schema.get("$ref")
    if isinstance(reference, str) and reference.startswith("#/$defs/"):
        schema = root.get("$defs", {}).get(reference.removeprefix("#/$defs/"), {})
        return _check(value, schema, root, path)

    name = "the result" if path == "result" else path
    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_TYPES.get(kind, lambda _: True)(value) for kind in types):
            return f"{name} should be {' or '.join(map(str, types))}, got {reprlib.repr(value)}"
    if "const" in schema and not _same(value, schema["const"]):
        return f"{name} should be {reprlib.repr(schema['const'])}, got {reprlib.repr(value)}"
    options = schema.get("enum")
    if isinstance(options, list) and not any(_same(value, option) for option in options):
        return f"{name} should be one of {reprlib.repr(options)}, got {reprlib.repr(value)}"
    for keyword in ("anyOf", "oneOf"):
        variants = schema.get(keyword)
        if (
            isinstance(variants, list)
            and variants
            and all(_check(value, variant, root, path) for variant in variants)
        ):
            return f"{name} should match one of the {keyword} schemas, got {reprlib.repr(value)}"

    if isinstance(value, Mapping):
        properties = schema.get("properties")
        properties = properties if isinstance(properties, Mapping) else {}
        additional = None if "patternProperties" in schema else schema.get("additionalProperties")
        for required in schema.get("required") or ():
            if required not in value:
                return f"{name} is missing {required!r}"
        for key, item in value.items():
            if key in properties:
                found = _check(item, properties[key], root, f"{path}[{key!r}]")
            elif additional is False:
                return f"{name} has {key!r}, which the schema does not allow"
            else:
                found = _check(item, additional, root, f"{path}[{key!r}]")
            if found:
                return found
    if isinstance(value, (list, tuple)) and isinstance(schema.get("items"), Mapping):
        for index, item in enumerate(value):
            found = _check(item, schema["items"], root, f"{path}[{index}]")
            if found:
                return found
    return None


def _same(value: Any, expected: Any) -> bool:
    return value == expected and isinstance(value, bool) == isinstance(expected, bool)
