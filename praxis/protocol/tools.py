"""Tool declarations, schema validation, resolved effects and execution receipts."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from ipaddress import ip_address
from numbers import Real

from jsonschema import exceptions as jsonschema_exceptions  # type: ignore[import-untyped]
from jsonschema.protocols import (  # type: ignore[import-untyped]
    Validator as JsonSchemaValidator,
)
from jsonschema.validators import validator_for  # type: ignore[import-untyped]
from referencing import Registry
from referencing.exceptions import Unresolvable

from praxis.protocol.items import Item
from praxis.protocol.json import JsonValue, canonical_json, freeze_json, require_utf8, thaw_json
from praxis.protocol.messages import Missing, ToolCall, ToolError
from praxis.protocol.messages import ToolResult as PublicResult
from praxis.protocol.permission import Decision, PermissionContext
from praxis.protocol.sandbox import ToolExecContext

_MAX_VALIDATION_PATH_LENGTH = 256
_MAX_VALIDATION_MESSAGE_LENGTH = 512


def _bounded_text(value: str, *, limit: int) -> str:
    value = " ".join(value.split())
    if len(value) <= limit:
        return value
    return f"{value[: limit - 1]}…"


class ToolValidationError(ValueError):
    """Bounded, caller-safe details for one tool schema validation failure."""

    path: str
    message: str

    def __init__(self, *, path: str, message: str) -> None:
        self.path = _bounded_text(path, limit=_MAX_VALIDATION_PATH_LENGTH)
        self.message = _bounded_text(message, limit=_MAX_VALIDATION_MESSAGE_LENGTH)
        super().__init__(f"{self.path}: {self.message}")


def _require_non_empty_string(value: object, *, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    require_utf8(value)


def _require_exact_bool(value: object, *, field_name: str) -> None:
    if type(value) is not bool:
        raise TypeError(f"{field_name} must be a bool")


def _freeze_mapping(value: Mapping[str, object], *, path: str) -> Mapping[str, JsonValue]:
    frozen = freeze_json(value, path=path)
    if not isinstance(frozen, Mapping):
        raise TypeError(f"{path} must be a mapping")
    return frozen


def _canonical_json(value: object, *, subject: str) -> JsonValue:
    try:
        return freeze_json(value, path=subject)
    except (TypeError, ValueError):
        raise ToolValidationError(
            path="$",
            message=f"{subject} must contain only finite JSON-compatible values",
        ) from None


def _canonical_mapping(value: Mapping[str, object], *, subject: str) -> Mapping[str, JsonValue]:
    canonical = _canonical_json(value, subject=subject)
    if not isinstance(canonical, Mapping):
        raise ToolValidationError(path="$", message=f"{subject} must be an object")
    return canonical


class ToolEffect(StrEnum):
    READ_WORKSPACE = "read_workspace"
    WRITE_WORKSPACE = "write_workspace"
    EXECUTE_PROCESS = "execute_process"
    NETWORK = "network"
    DESTRUCTIVE = "destructive"


_LOCAL_SIDE_EFFECTS = frozenset(
    {
        ToolEffect.WRITE_WORKSPACE,
        ToolEffect.EXECUTE_PROCESS,
        ToolEffect.DESTRUCTIVE,
    }
)


class CancellationMode(StrEnum):
    COOPERATIVE = "cooperative"
    MANAGED_PROCESS = "managed_process"
    REMOTE_BEST_EFFORT = "remote_best_effort"
    NOT_CANCELLABLE = "not_cancellable"


class ToolSource(StrEnum):
    """Declared tool origin. A name or revision cannot establish provenance."""

    BUILTIN = "builtin"
    MCP = "mcp"


class InterruptBehavior(StrEnum):
    CANCEL = "cancel"
    FINISH_CURRENT = "finish_current"


class ResultStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    DENIED = "denied"
    NOT_EXECUTED = "not_executed"
    OUTCOME_UNKNOWN = "outcome_unknown"
    PAUSED = "paused"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class ToolTarget:
    kind: str
    value: str
    lexical_path: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.kind, field_name="target kind")
        _require_non_empty_string(self.value, field_name="target value")
        if self.lexical_path is not None:
            if self.kind != "path":
                raise ValueError("only a path target can carry a lexical path")
            _require_non_empty_string(self.lexical_path, field_name="target lexical path")

    def policy_paths(self) -> tuple[str, ...]:
        if self.kind != "path":
            return ()
        if self.lexical_path is not None and self.lexical_path != self.value:
            return self.lexical_path, self.value
        return (self.value,)


def normalize_process_network_domain(value: str) -> str:
    """Accept an exact ASCII DNS name for a subprocess network grant."""
    host = value.lower().removesuffix(".")
    if len(host) > 253 or "." not in host or not all(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in host.split(".")
    ):
        raise ValueError("network domain must be an exact DNS name without a port, wildcard or path")
    try:
        ip_address(host)
    except ValueError:
        return host
    raise ValueError("network domain must be a DNS name, not an IP address")


@dataclass(frozen=True, slots=True)
class ResolvedUse:
    """Concrete effects and targets used for authorization and sandboxing."""

    effects: frozenset[ToolEffect]
    targets: tuple[ToolTarget, ...]
    process_read_only: bool = False
    process_isolated: bool = False
    network_domains: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        effects = frozenset(self.effects)
        if any(not isinstance(effect, ToolEffect) for effect in effects):
            raise TypeError("effects must contain ToolEffect values")
        targets = tuple(self.targets)
        if any(not isinstance(target, ToolTarget) for target in targets):
            raise TypeError("targets must contain ToolTarget values")
        if not isinstance(self.process_read_only, bool):
            raise TypeError("process_read_only must be a bool")
        if not isinstance(self.process_isolated, bool):
            raise TypeError("process_isolated must be a bool")
        domains = tuple(sorted({normalize_process_network_domain(host) for host in self.network_domains}))
        if domains and not {ToolEffect.NETWORK, ToolEffect.EXECUTE_PROCESS} <= effects:
            raise ValueError("scoped process network requires both process and network effects")
        if domains and not all(ToolTarget(kind="network_domain", value=host) in targets for host in domains):
            raise ValueError("process network domains must also be declared as targets")
        object.__setattr__(self, "network_domains", domains)
        object.__setattr__(self, "effects", effects)
        object.__setattr__(self, "targets", targets)


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Immutable model-facing projection of a tool."""

    name: str
    description: str
    input_schema: Mapping[str, JsonValue]
    input_examples: tuple[Mapping[str, JsonValue], ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_string(self.name, field_name="tool name")
        _require_non_empty_string(self.description, field_name="tool description")
        object.__setattr__(
            self,
            "input_schema",
            _freeze_mapping(self.input_schema, path="input_schema"),
        )
        examples = tuple(
            _freeze_mapping(example, path=f"input_examples[{i}]") for i, example in enumerate(self.input_examples)
        )
        for example in examples:
            json_schema_input(self.input_schema)(example)
        object.__setattr__(self, "input_examples", examples)

    def to_dict(self) -> dict[str, object]:
        fields: dict[str, object] = dict(
            name=self.name, description=self.description, input_schema=thaw_json(self.input_schema)
        )
        if self.input_examples:
            fields["input_examples"] = thaw_json(self.input_examples)
        return fields

    @property
    def model_description(self) -> str:
        """Project examples into ordinary function descriptions on compatible adapters."""
        if not self.input_examples:
            return self.description
        return self.description + "\nExample inputs:\n" + "\n".join(map(canonical_json, self.input_examples))


@dataclass(frozen=True, slots=True)
class BoundCall(ToolCall):
    """A host-bound declaration, including its precise origin for resume and approval."""

    declaration_seq: int
    retry_of: Item | None = None
    request: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        ToolCall.__post_init__(self)
        if type(self.declaration_seq) is not int or self.declaration_seq < 1:
            raise ValueError("declaration_seq must be a positive integer")
        if self.request is not None:
            object.__setattr__(self, "request", _freeze_mapping(self.request, path="request"))


@dataclass(frozen=True, slots=True)
class ExecutionError(ToolError):
    """A host execution failure with a more specific settlement than error."""

    status: ResultStatus

    def __post_init__(self) -> None:
        ToolError.__post_init__(self)
        if self.status not in (
            ResultStatus.ERROR,
            ResultStatus.OUTCOME_UNKNOWN,
            ResultStatus.CANCELLED,
            ResultStatus.TIMEOUT,
        ):
            raise ValueError("invalid execution failure")


@dataclass(frozen=True, slots=True)
class ToolReturn:
    """Unbound runner value. Only the host can create a dispatch or bind an ID."""

    output: JsonValue | Missing = Missing.OUTPUT
    error: ToolError | None = None
    evidence: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.error is not None and not isinstance(self.error, ToolError):
            raise TypeError("expected ToolError")
        if isinstance(self.output, Missing):
            if self.error is None:
                raise ValueError("tool return needs output or error")
        elif self.status == ResultStatus.OUTCOME_UNKNOWN:
            raise ValueError("an unknown outcome cannot have output")
        else:
            object.__setattr__(self, "output", freeze_json(self.output, path="output"))
        object.__setattr__(self, "evidence", _freeze_mapping(self.evidence, path="evidence"))

    @property
    def status(self) -> ResultStatus:
        if isinstance(self.error, ExecutionError):
            return self.error.status
        return ResultStatus.ERROR if self.error else ResultStatus.OK

    def public(self, call_id: str) -> PublicResult:
        error = ToolError(self.error.code, self.error.message) if self.error else None
        return PublicResult(call_id, self.output, error)


type ValidateInput = Callable[[Mapping[str, JsonValue]], Mapping[str, JsonValue]]
type ToolRunner = Callable[[Mapping[str, JsonValue], ToolExecContext], ToolReturn | Awaitable[ToolReturn]]
type ResolveUse = Callable[[Mapping[str, JsonValue]], ResolvedUse]
# Tool callbacks can only restrict an operation. None leaves the policy decision unchanged.
type CheckPermission = Callable[[ResolvedUse, PermissionContext], Decision | None]


def _json_path(parts: Iterable[str | int]) -> str:
    path = "$"
    for part in parts:
        path += f"[{part}]" if isinstance(part, int) else f".{part}"
    return _bounded_text(path, limit=_MAX_VALIDATION_PATH_LENGTH)


def _jsonschema_error_path(error: jsonschema_exceptions.ValidationError) -> str:
    parts = list(error.absolute_path)
    if error.validator == "required" and isinstance(error.instance, Mapping):
        for name in error.validator_value:
            if isinstance(name, str) and name not in error.instance:
                parts.append(name)
                break
    elif (
        error.validator == "additionalProperties"
        and isinstance(error.instance, Mapping)
        and not error.schema.get("patternProperties")
    ):
        properties = error.schema.get("properties", {})
        if isinstance(properties, Mapping):
            for name in error.instance:
                if name not in properties:
                    parts.append(name)
                    break
    return _json_path(parts)


def _tool_error_from_jsonschema_validation(
    error: jsonschema_exceptions.ValidationError,
) -> ToolValidationError:
    validator = error.validator if isinstance(error.validator, str) else "validation"
    # Report the constraint, never the rejected value or the full validator
    # message (which may contain credentials from the request).
    expected = error.validator_value
    if validator == "required":
        message = "required field is missing"
    elif validator == "additionalProperties":
        message = "unexpected field, use only the published properties"
    elif validator == "type" and isinstance(expected, str):
        message = f"expected {expected}"
    elif validator in {"minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"}:
        message = f"{validator} is {expected}"
    elif validator == "enum":
        message = "choose one of the published enum values"
    else:
        message = f"{validator}: validation failed"
    return ToolValidationError(path=_jsonschema_error_path(error), message=message)


def _tool_error_from_jsonschema_schema(
    error: jsonschema_exceptions.SchemaError,
) -> ToolValidationError:
    validator = error.validator if isinstance(error.validator, str) else "schema"
    return ToolValidationError(
        path=_json_path(error.absolute_path),
        message=f"{validator}: {error.message}",
    )


def _json_schema_validator(schema: Mapping[str, JsonValue]) -> JsonSchemaValidator:
    canonical_schema = _canonical_mapping(schema, subject="schema")
    schema_copy = thaw_json(canonical_schema)
    if not isinstance(schema_copy, dict):
        raise ToolValidationError(path="$", message="schema must be an object")

    if "$schema" in schema_copy:
        validator_type = validator_for(schema_copy, default=None)
        if validator_type is None:
            raise ToolValidationError(
                path="$.$schema",
                message="unsupported JSON Schema dialect",
            )
    else:
        validator_type = validator_for(schema_copy)
    try:
        validator_type.check_schema(schema_copy)
    except jsonschema_exceptions.SchemaError as error:
        raise _tool_error_from_jsonschema_schema(error) from None
    return validator_type(schema_copy, registry=Registry())


def _validate_with_json_schema(
    validator: JsonSchemaValidator,
    canonical_value: JsonValue,
) -> None:
    instance = thaw_json(canonical_value)
    try:
        error = next(validator.iter_errors(instance), None)
    except Unresolvable:
        raise ToolValidationError(
            path="$",
            message="schema reference could not be resolved locally",
        ) from None
    if error is not None:
        raise _tool_error_from_jsonschema_validation(error)


def json_schema_input(
    schema: Mapping[str, JsonValue],
    *,
    normalize_integers: bool = True,
) -> ValidateInput:
    """Compile once and normalize declared top-level integer fields after validation.

    JSON Schema accepts integral floats. Local tools need Python integers for
    indexing and a stable approval digest. Remote tools can preserve the
    original representation. Number fields and unknown properties stay intact.
    """

    validator = _json_schema_validator(schema)
    properties = schema.get("properties")
    integers = frozenset(
        key for key, definition in properties.items()
        if isinstance(definition, Mapping) and definition.get("type") == "integer"
    ) if normalize_integers and isinstance(properties, Mapping) else frozenset()

    def validate(arguments: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        canonical_arguments = _canonical_mapping(arguments, subject="input")
        _validate_with_json_schema(validator, canonical_arguments)
        normalized = {
            key: int(value) for key in integers
            if isinstance(value := canonical_arguments.get(key), float)
        }
        if normalized:
            return _canonical_mapping({**canonical_arguments, **normalized}, subject="input")
        return canonical_arguments

    return validate


def args_digest(arguments: Mapping[str, JsonValue]) -> str:
    """参数规范化摘要:键序无关,供审计与幂等判断使用。"""
    payload = canonical_json(arguments)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Tool:
    """A model-facing definition, executable behavior and host-side permission and scheduling constraints."""

    definition: ToolDefinition
    validate_input: ValidateInput
    run: ToolRunner
    static_effects: frozenset[ToolEffect]
    resolve_use: ResolveUse
    idempotent: bool
    # Opt in only when the runner can overlap other shared calls without changing shared state.
    # Admission also considers the resolved effects, hooks, and the permission decision.
    concurrency_safe: bool
    cancellation_mode: CancellationMode
    interrupt_behavior: InterruptBehavior
    timeout_seconds: float
    max_model_output_bytes: int
    check_permission: CheckPermission | None = None
    source: ToolSource = ToolSource.BUILTIN
    approval_binding: str | None = None
    # Host-only discovery metadata. Never expose callbacks or raw catalogs in model schemas.
    discovery_group: str | None = None
    search_hint: str = ""
    active: Callable[[], bool] | None = None
    recover_result: Callable[[str], ToolReturn | None] | None = None
    # Observe a conditional mutation under the workspace lease, without changing files.
    prepare_write: Callable[[Mapping[str, JsonValue], ResolvedUse, int], Mapping[str, JsonValue] | None] | None = None
    restore_write: Callable[[Mapping[str, JsonValue], Mapping[str, JsonValue], int], None] | None = None

    # Normally direct. Only fall back to this group when the measured request cannot fit.
    overflow_group: str | None = None
    implementation: str = "1"
    program_versions: Mapping[str, str] | None = None
    config_snapshot: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.implementation, field_name="implementation")
        if self.config_snapshot is not None:
            frozen = _freeze_mapping(self.config_snapshot, path="config_snapshot")
            if hashlib.sha256(canonical_json(frozen).encode()).hexdigest() != self.approval_binding:
                raise ValueError("config snapshot does not match its digest")
            object.__setattr__(self, "config_snapshot", frozen)
        if self.program_versions is not None:
            if (
                not self.program_versions
                or self.source != ToolSource.BUILTIN
                or self.config_snapshot
                != {"network": False, "workspace": "none", "tool_versions": self.program_versions}
                or self.static_effects != {ToolEffect.EXECUTE_PROCESS}
                or not all(
                    isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in self.program_versions.values()
                )
            ):
                raise ValueError("invalid program grants")
            object.__setattr__(
                self, "program_versions", _freeze_mapping(self.program_versions, path="program_versions")
            )
        if not isinstance(self.definition, ToolDefinition):
            raise TypeError("definition must be a ToolDefinition")
        for name in ("validate_input", "run", "resolve_use"):
            if not callable(getattr(self, name)):
                raise TypeError(f"{name} must be callable")
        if self.discovery_group is not None:
            _require_non_empty_string(self.discovery_group, field_name="discovery_group")
        if self.overflow_group is not None:
            _require_non_empty_string(self.overflow_group, field_name="overflow_group")
            if self.discovery_group is not None or self.source == ToolSource.MCP:
                raise ValueError("only direct built-ins can have an overflow group")
        if not isinstance(self.search_hint, str):
            raise TypeError("search_hint must be a string")
        if self.active is not None and not callable(self.active):
            raise TypeError("active must be callable or None")
        if self.check_permission is not None and not callable(self.check_permission):
            raise TypeError("check_permission must be callable or None")
        if self.recover_result is not None and not callable(self.recover_result):
            raise TypeError("recover_result must be callable or None")

        static_effects = frozenset(self.static_effects)
        if any(not isinstance(effect, ToolEffect) for effect in static_effects):
            raise TypeError("static_effects must contain ToolEffect values")
        object.__setattr__(self, "static_effects", static_effects)
        if not isinstance(self.cancellation_mode, CancellationMode):
            raise TypeError("cancellation_mode must be a CancellationMode")
        if not isinstance(self.interrupt_behavior, InterruptBehavior):
            raise TypeError("interrupt_behavior must be an InterruptBehavior")
        if not isinstance(self.source, ToolSource):
            raise TypeError("source must be a ToolSource")
        _require_exact_bool(self.idempotent, field_name="idempotent")
        _require_exact_bool(self.concurrency_safe, field_name="concurrency_safe")
        if (
            static_effects & _LOCAL_SIDE_EFFECTS
            and self.cancellation_mode is CancellationMode.NOT_CANCELLABLE
        ):
            raise ValueError(
                "local side-effecting tools cannot use cancellation mode not_cancellable"
            )

        if isinstance(self.timeout_seconds, bool) or not isinstance(
            self.timeout_seconds,
            Real,
        ):
            raise TypeError("timeout_seconds must be a real number")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive finite number")
        if not isinstance(self.max_model_output_bytes, int) or isinstance(
            self.max_model_output_bytes,
            bool,
        ):
            raise ValueError("max_model_output_bytes must be a positive integer")
        if self.max_model_output_bytes <= 0:
            raise ValueError("max_model_output_bytes must be a positive integer")
