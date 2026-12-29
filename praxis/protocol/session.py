"""Settings shared by the public SDK and every session builder."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from hashlib import sha256

from praxis.protocol.budget import UNLIMITED, Limits
from praxis.protocol.completion import COMPLETION_POLICY_KEY, CompletionPolicy, completion_from_binding
from praxis.protocol.json import JsonValue, canonical_json
from praxis.protocol.models import REASONING_EFFORTS, ModelSpec, ReasoningEffort


@dataclass(frozen=True, slots=True)
class SessionOptions:
    """Initial settings for a new session. A resumed turn retains its own binding."""

    budget: Limits = UNLIMITED
    enable_memory: bool = False
    enable_delivery: bool = False
    completion_policy: CompletionPolicy | None = None
    tool_mode: str = "auto"
    enable_program: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.budget, Limits):
            raise TypeError("budget must be a Limits value")
        for field in fields(self.budget):
            value = getattr(self.budget, field.name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{field.name} must be a non-negative integer or None")
        if type(self.enable_memory) is not bool or type(self.enable_delivery) is not bool:
            raise TypeError("enable_memory and enable_delivery must be booleans")
        if type(self.enable_program) is not bool:
            raise TypeError("enable_program must be boolean")
        if self.tool_mode not in ("auto", "full"):
            raise ValueError("tool_mode must be auto or full")
        if self.completion_policy is not None:
            if not isinstance(self.completion_policy, CompletionPolicy):
                raise TypeError("completion_policy must be a CompletionPolicy")
            object.__setattr__(self, "enable_delivery", True)


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    """The configured alias and the destination that actually receives the history."""

    wire_id: str | None = None
    alias: str | None = None
    endpoint_digest: str | None = None

    @classmethod
    def from_spec(cls, spec: ModelSpec) -> ModelIdentity:
        # Keep endpoint URLs (which can contain private data) out of the log.
        endpoint = canonical_json([spec.provider, (spec.base_url or "").rstrip("/")])
        return cls(spec.wire_model_id, spec.model_id, sha256(endpoint.encode()).hexdigest())

    @classmethod
    def from_mapping(cls, data: Mapping[str, JsonValue]) -> ModelIdentity:
        alias = data.get("model_alias")
        endpoint = data.get("model_endpoint_digest")
        wire = data.get("model")
        # A lone model label predates runtime bindings. Registered destinations
        # have a digest and may legitimately use the literal model name "unknown".
        if not endpoint and (wire == "unknown" or (not alias and "tool_mode" not in data)):
            wire = None
        return cls(
            wire if isinstance(wire, str) and wire else None,
            alias if isinstance(alias, str) else None,
            endpoint if isinstance(endpoint, str) else None,
        )

    def matches(self, current: ModelIdentity) -> bool:
        # Older records and injected adapters can lack part of the identity.
        return (
            (self.alias is None or self.alias == current.alias)
            and (self.wire_id is None or self.wire_id == current.wire_id)
            and (self.endpoint_digest is None or self.endpoint_digest == current.endpoint_digest)
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnBinding:
    """Fixed execution choices. Permission ceilings, prices and remaining budget are live."""

    model: ModelIdentity
    tool_mode: str | None
    enable_subagents: bool | None
    enable_program: bool
    enable_delivery: bool
    enable_memory: bool
    completion_policy: CompletionPolicy | None
    reasoning_effort: ReasoningEffort | None

    @classmethod
    def from_mapping(cls, data: Mapping[str, JsonValue]) -> TurnBinding:
        mode = data.get("tool_mode")
        children = data.get("enable_subagents")
        effort = data.get("reasoning_effort")
        return cls(
            model=ModelIdentity.from_mapping(data),
            tool_mode=mode if isinstance(mode, str) else None,
            enable_subagents=children if isinstance(children, bool) else None,
            enable_program=data.get("enable_program") is True,
            enable_delivery=data.get("enable_delivery") is True,
            enable_memory=data.get("enable_memory") is True,
            completion_policy=completion_from_binding(data),
            reasoning_effort=effort if effort in REASONING_EFFORTS else None,
        )

    def to_dict(self) -> dict[str, JsonValue]:
        data: dict[str, JsonValue] = {"model": self.model.wire_id or "unknown"}
        if self.model.alias is not None:
            data["model_alias"] = self.model.alias
        if self.model.endpoint_digest is not None:
            data["model_endpoint_digest"] = self.model.endpoint_digest
        if self.reasoning_effort is not None:
            data["reasoning_effort"] = self.reasoning_effort
        if self.tool_mode is not None:
            data["tool_mode"] = self.tool_mode
        if self.enable_subagents is not None:
            data["enable_subagents"] = self.enable_subagents
        if self.enable_program:
            data["enable_program"] = True
        if self.enable_memory:
            data["enable_memory"] = True
        if self.enable_delivery:
            data["enable_delivery"] = True
        if self.completion_policy is not None:
            data[COMPLETION_POLICY_KEY] = self.completion_policy.model_dump(mode="python")
        return data

    def restore_options(self, options: SessionOptions, *, memory_available: bool) -> SessionOptions:
        return replace(
            options,
            tool_mode=self.tool_mode or "full",
            enable_program=self.enable_program,
            enable_memory=self.enable_memory and memory_available,
            enable_delivery=self.enable_delivery,
            completion_policy=self.completion_policy,
        )

    def mismatch(self, current: TurnBinding) -> str | None:
        """Only compare choices that require a different client or tool registry."""
        if not self.model.matches(current.model):
            return "model"
        if self.tool_mode is not None and self.tool_mode != current.tool_mode:
            return "tool_mode"
        if self.enable_subagents is not None and self.enable_subagents != current.enable_subagents:
            return "enable_subagents"
        if self.enable_program != current.enable_program:
            return "enable_program"
        if self.enable_delivery != current.enable_delivery:
            return "enable_delivery"
        # Old root Turns recorded a memory preference before tool sets were bound.
        # A host without memory may still run them, but must never add memory.
        if self.enable_memory != current.enable_memory and (self.tool_mode is not None or current.enable_memory):
            return "enable_memory"
        return None
