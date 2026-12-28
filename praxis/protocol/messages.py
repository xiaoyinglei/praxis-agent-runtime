"""Public tool blocks. Missing output and JSON null are distinct."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from praxis.protocol.json import JsonValue, freeze_json, require_utf8, thaw_json


class Missing(Enum):
    OUTPUT = 0


def _required(value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError("expected a non-empty string")
    require_utf8(value)


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    input: Mapping[str, JsonValue]
    type: Literal["tool_call"] = field(default="tool_call", init=False)

    def __post_init__(self) -> None:
        _required(self.call_id)
        _required(self.name)
        if not isinstance(self.input, Mapping):
            raise TypeError("input must be a JSON object")
        object.__setattr__(self, "input", freeze_json(self.input, path="input"))

    @classmethod
    def from_dict(cls, block: object) -> ToolCall:
        if not isinstance(block, Mapping) or set(block) != {"type", "call_id", "name", "input"}:
            raise ValueError("expected only type, call_id, name and input")
        if block["type"] != "tool_call":
            raise ValueError("expected a tool_call block")
        return cls(block["call_id"], block["name"], block["input"])

    def block(self) -> dict[str, JsonValue]:
        return {"type": self.type, "call_id": self.call_id, "name": self.name, "input": self.input}

    def to_dict(self) -> dict[str, object]:
        return dict(type=self.type, call_id=self.call_id, name=self.name, input=thaw_json(self.input))


@dataclass(frozen=True, slots=True)
class ToolError:
    code: str
    message: str

    def __post_init__(self) -> None:
        _required(self.code)
        _required(self.message)


@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    output: JsonValue | Missing = Missing.OUTPUT
    error: ToolError | None = None
    type: Literal["tool_result"] = field(default="tool_result", init=False)

    def __post_init__(self) -> None:
        _required(self.call_id)
        if self.error is not None and not isinstance(self.error, ToolError):
            raise TypeError("expected ToolError")
        if self.has_output:
            object.__setattr__(self, "output", freeze_json(self.output, path="output"))
        elif self.error is None:
            raise ValueError("result needs output or error")

    @property
    def has_output(self) -> bool:
        return self.output is not Missing.OUTPUT

    def value(self) -> dict[str, JsonValue]:
        fields: dict[str, JsonValue] = {}
        if not isinstance(self.output, Missing):
            fields["output"] = self.output
        if self.error:
            fields["error"] = {"code": self.error.code, "message": self.error.message}
        return fields

    def to_dict(self) -> dict[str, object]:
        return dict(type=self.type, call_id=self.call_id, **{k: thaw_json(v) for k, v in self.value().items()})

    @classmethod
    def from_payload(cls, payload: Mapping[str, JsonValue]) -> ToolResult:
        call_id = payload.get("call_id")
        if not isinstance(call_id, str):
            raise TypeError("invalid call_id")
        error = None
        if "error" in payload:
            raw = payload["error"]
            if not isinstance(raw, Mapping) or set(raw) != {"code", "message"}:
                raise TypeError("invalid error")
            code, message = raw["code"], raw["message"]
            if not isinstance(code, str) or not isinstance(message, str):
                raise TypeError("invalid tool error fields")
            error = ToolError(code, message)
        return cls(call_id, payload.get("output", Missing.OUTPUT), error)


def error_code(payload: Mapping[str, JsonValue]) -> str | None:
    error = payload.get("error")
    if isinstance(error, Mapping) and isinstance(code := error.get("code"), str):
        return code
    return None
