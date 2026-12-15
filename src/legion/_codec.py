"""JSON for what a store keeps: text, numbers, lists, dicts and bytes.

JSON has no bytes, no non-finite floats and only text keys, so those are
written tagged.
"""

from __future__ import annotations

import base64
import json
import math
from typing import Any

_FLOAT_TAGS = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}


def dumps(value: Any) -> bytes:
    return json.dumps(_encode(value), separators=(",", ":")).encode("ascii")


def loads(data: bytes) -> Any:
    return _decode(json.loads(data))


def _encode(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {"$float": "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")}
    if isinstance(value, bytes):
        return {"$bytes": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        if all(isinstance(key, str) and not key.startswith("$") for key in value):
            return {key: _encode(item) for key, item in value.items()}
        return {"$map": [[_encode(key), _encode(item)] for key, item in value.items()]}
    raise TypeError(f"cannot be stored: {type(value).__name__}")


def _decode(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        if len(value) == 1:
            if "$bytes" in value:
                return base64.b64decode(value["$bytes"])
            if "$float" in value:
                return _FLOAT_TAGS[value["$float"]]
            if "$map" in value:
                return {_decode(key): _decode(item) for key, item in value["$map"]}
        return {key: _decode(item) for key, item in value.items()}
    return value
