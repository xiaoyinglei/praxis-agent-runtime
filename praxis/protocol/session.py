"""Settings shared by the public SDK and every session builder."""

from __future__ import annotations

from dataclasses import dataclass, fields

from praxis.protocol.budget import UNLIMITED, Limits
from praxis.protocol.completion import CompletionPolicy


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
