"""Read-only import of bundled and personal chat models into Praxis ModelEntry values."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from praxis.adapters.config.catalog_io import discover_git_worktree, load_model_yaml, validate_user_config_path
from praxis.adapters.config.store import ConnectionEntry, ModelEntry
from praxis.protocol.floor import host_config_dir
from praxis.protocol.models import CostMicros, ModelSpec
from praxis.protocol.models import ModelProvider as Provider

_ENVIRONMENT_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_http_url(value: str | None, *, field_name: str) -> str | None:
    """Validate a secret-free absolute endpoint suitable for persistence."""

    if value is None:
        return None
    if any(character.isspace() for character in value):
        raise ValueError(f"{field_name} must not contain whitespace")
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in value):
        raise ValueError(f"{field_name} must not contain ASCII control characters")
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.netloc or parts.hostname is None:
        raise ValueError(f"{field_name} must be an absolute HTTP(S) URL")
    try:
        _ = parts.port
    except ValueError as error:
        raise ValueError(f"{field_name} contains an invalid port") from error
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError(f"{field_name} must not contain credentials, query parameters, or fragments")
    return value


def validate_api_key_env_name(value: str | None) -> str | None:
    if value is not None and _ENVIRONMENT_NAME_PATTERN.fullmatch(value) is None:
        raise ValueError("api_key_env must be an environment-variable name")
    return value


class ReasoningCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    supported_efforts: tuple[str, ...] | None = None
    default_effort: str | None = None
    effort_parameter: Literal["reasoning_effort"] = "reasoning_effort"
    thinking_toggle: Literal["thinking", "chat_template_kwargs"] | None = None

    @field_validator("supported_efforts")
    @classmethod
    def valid_levels(cls, levels: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if levels is not None and (
            len(set(levels)) != len(levels)
            or any(not level or level != level.strip() or level in {"default", "off"} for level in levels)
        ):
            raise ValueError("reasoning efforts must be unique nonempty levels excluding default/off")
        return levels

    @model_validator(mode="after")
    def valid_default(self) -> Self:
        if self.default_effort is not None and self.default_effort not in (self.supported_efforts or ()):
            raise ValueError("default_effort must be in supported_efforts")
        return self


class ModelProvider(StrEnum):
    """Provider names used by historical YAML files."""

    MLX = "mlx"
    OLLAMA = "ollama"
    OPENAI_COMPATIBLE = "openai_compatible"


@dataclass(frozen=True, slots=True)
class NormalizedModelEndpoint:
    base_url: str
    location: Literal["local", "cloud"]


def normalize_model_endpoint(
    *,
    provider: ModelProvider,
    base_url: str | None,
    location: Literal["local", "cloud"] | None,
) -> NormalizedModelEndpoint:
    """Return the one endpoint/location pair used by validation and execution."""

    effective_url = base_url
    if effective_url is None:
        effective_url = "http://localhost:11434" if provider is ModelProvider.OLLAMA else "http://127.0.0.1:8080/v1"
    validated_url = validate_http_url(effective_url, field_name="base_url")
    assert validated_url is not None
    host = urlsplit(validated_url).hostname
    assert host is not None
    endpoint_location: Literal["local", "cloud"] = "local" if _is_loopback_host(host) else "cloud"
    if provider in {ModelProvider.MLX, ModelProvider.OLLAMA} and endpoint_location != "local":
        raise ValueError(f"provider {provider.value!r} requires a local loopback endpoint")
    if location is not None and location != endpoint_location:
        raise ValueError(f"location={location!r} conflicts with endpoint location {endpoint_location!r}")
    return NormalizedModelEndpoint(base_url=validated_url, location=endpoint_location)


def _is_loopback_host(host: str) -> bool:
    normalized = host.rstrip(".").lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(normalized)
    except OSError:
        return False
    return ipaddress.ip_address(packed).is_loopback


class Thinking(BaseModel, extra="forbid"):
    type: Literal["enabled", "disabled"]


class ChatTemplate(BaseModel, extra="forbid"):
    enable_thinking: bool = Field(strict=True)


class ProviderOptions(BaseModel, extra="forbid"):
    thinking: Thinking | None = None
    chat_template_kwargs: ChatTemplate | None = None


class RequestDefaults(BaseModel, extra="forbid"):
    """Allow only generation parameters, never transport settings or credentials."""

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    parallel_tool_calls: bool | None = Field(default=None, strict=True)
    seed: int | None = Field(default=None, ge=-(2**63), lt=2**63, strict=True)
    provider_options: ProviderOptions | None = None
    max_output_tokens: int | None = Field(default=None, gt=0, strict=True)
    reasoning_effort: str | None = Field(default=None, min_length=1)


class CatalogModel(BaseModel):
    """One normalized chat-model declaration."""

    model_config = ConfigDict(extra="forbid")

    provider: ModelProvider
    remote_model_id: str | None = Field(default=None, min_length=1)
    tokenizer_model: str | None = Field(default=None, min_length=1)

    provider_name: str | None = None
    protocol: str | None = None

    # Praxis 默认使用的 context window。
    context_window_tokens: int = Field(gt=0, strict=True)

    # 模型/provider 明确的单次输出上限。
    max_output_tokens: int | None = Field(default=None, gt=0, strict=True)

    timeout_seconds: float = Field(default=120.0, gt=0, allow_inf_nan=False)

    base_url: str | None = None
    api_key_env: str | None = None

    defaults: RequestDefaults = Field(default_factory=RequestDefaults)

    supports_tools: bool = Field(default=True, strict=True)
    supports_structured_output: bool = Field(default=True, strict=True)
    supported_cache_parameters: tuple[Literal["prompt_cache_key", "prompt_cache_retention"], ...] = ()

    location: Literal["local", "cloud"] | None = None

    input_cost_per_1m: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output_cost_per_1m: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cache_read_cost_per_1m: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cache_write_cost_per_1m: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    # Read old launch metadata without starting a process or persisting it.
    runtime: dict[str, Any] | None = Field(default=None, exclude=True)
    continuation_summary_role: Literal["context", "assistant"] = "context"
    reasoning: ReasoningCapabilities | None = None

    @field_validator("base_url")
    @classmethod
    def validate_base_url(
        cls,
        value: str | None,
    ) -> str | None:
        return validate_http_url(
            value,
            field_name="base_url",
        )

    @field_validator("api_key_env")
    @classmethod
    def validate_api_key_environment_name(
        cls,
        value: str | None,
    ) -> str | None:
        return validate_api_key_env_name(value)

    @field_validator("defaults", mode="before")
    @classmethod
    def reject_null_request_defaults(
        cls,
        value: object,
    ) -> object:
        if isinstance(value, dict):
            null_path = _first_null_path(value)
            if null_path is not None:
                raise ValueError(f"model defaults do not accept null: {null_path}")
        return value

    @model_validator(mode="after")
    def validate_capabilities(self) -> CatalogModel:
        if self.max_output_tokens is not None and self.max_output_tokens > self.context_window_tokens:
            raise ValueError("max_output_tokens must not exceed context_window_tokens")

        _ = normalize_model_endpoint(
            provider=self.provider,
            base_url=self.base_url,
            location=self.location,
        )

        return self


def _first_null_path(value: dict[object, object], *, prefix: str = "") -> str | None:
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if item is None:
            return path
        if isinstance(item, dict):
            nested = _first_null_path(item, prefix=path)
            if nested is not None:
                return nested
    return None


class Catalog(BaseModel):
    """Agent 模型配置：只声明可用模型，不绑定具体运行节点角色。"""

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    llm_stage_budgets: dict[str, Any] = Field(default_factory=dict, exclude=True)
    models: dict[str, CatalogModel] = Field(default_factory=dict)
    default_model: str
    fallback_model: str | None = None
    auto_compact_token_limit: int | None = Field(default=None, gt=0, strict=True)

    @field_validator("models", mode="before")
    @classmethod
    def validate_model_ids(cls, value: object) -> object:
        if isinstance(value, dict):
            for model_id in value:
                if type(model_id) is not str or not model_id or model_id != model_id.strip():
                    raise ValueError("model keys must be non-empty trimmed IDs")
        return value

    @model_validator(mode="after")
    def validate_model_refs(self) -> Catalog:
        if not self.models:
            raise ValueError("models must not be empty")

        if self.default_model not in self.models:
            raise ValueError(f"default_model not found in models: {self.default_model}")

        if self.fallback_model and self.fallback_model not in self.models:
            raise ValueError(f"fallback_model not found in models: {self.fallback_model}")

        return self


def dollars_per_1m_to_micros(value: str | int | float | Decimal) -> int:
    return int((Decimal(str(value)) * 1_000_000).to_integral_value(rounding=ROUND_HALF_UP))


def parse_catalog(payload: bytes | str) -> Catalog:
    raw = load_model_yaml(payload)
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), dict):
        raise ValueError("expected a model catalog")
    providers = raw.get("providers", {})
    defaults = raw.get("defaults", {})
    if not isinstance(providers, dict) or not isinstance(defaults, dict):
        raise ValueError("invalid providers or defaults")
    models = {}
    for alias, entry in raw["models"].items():
        if not isinstance(entry, dict):
            raise ValueError("invalid model entry")
        if entry.get("capability") != "chat":
            continue
        name = entry["provider"]
        values = {**providers.get(name, {}), **entry}
        values.pop("capability")
        values.pop("experimental", None)
        values["provider_name"] = name
        values["provider"] = values.get("protocol", name)
        for key in ("tools", "structured_output"):
            if key in values:
                values["supports_" + key] = values.pop(key)
        prices = values.pop("cost", {})
        if not isinstance(prices, dict):
            raise ValueError("invalid catalog prices")
        for field, price in prices.items():
            values[field.replace("_per_1m", "_cost_per_1m")] = price
        models[alias] = CatalogModel.model_validate(values)
    return Catalog(
        models=models,
        default_model=defaults.get("primary_model") or next(iter(models), ""),
        fallback_model=raw.get("fallback_model", defaults.get("fallback_model")),
        auto_compact_token_limit=raw.get("auto_compact_token_limit"),
    )


@cache
def bundled_catalog() -> Catalog:
    resource = files("praxis").joinpath("_data", "models.yaml")
    if not resource.is_file():
        resource = Path(__file__).resolve().parents[3] / "configs/agent-models.yaml"
    return parse_catalog(resource.read_bytes())


def catalog_entry(catalog: Catalog, alias: str) -> ModelEntry:
    model = catalog.models[alias]
    if model.provider is ModelProvider.MLX:
        raise ValueError("no Praxis adapter for MLX")
    provider: Provider = "ollama" if model.provider is ModelProvider.OLLAMA else "openai-compatible"
    endpoint = normalize_model_endpoint(provider=model.provider, base_url=model.base_url, location=model.location)
    connection = ConnectionEntry(f"catalog-{alias}", provider, endpoint.base_url, model.api_key_env, endpoint.location)
    defaults = model.defaults.model_dump(exclude_none=True)
    options = dict(defaults.get("provider_options", {}))
    options.update(
        {k: defaults[k] for k in ("top_p", "parallel_tool_calls", "seed", "reasoning_effort") if k in defaults}
    )
    rates = (
        model.input_cost_per_1m,
        model.output_cost_per_1m,
        model.cache_read_cost_per_1m,
        model.cache_write_cost_per_1m,
    )
    cost = CostMicros() if None in rates else CostMicros(*(dollars_per_1m_to_micros(v) for v in rates if v is not None))
    output = defaults.get("max_output_tokens") or model.max_output_tokens or 4096
    spec = ModelSpec(
        alias,
        provider=provider,
        remote_model_id=model.remote_model_id,
        base_url=endpoint.base_url,
        api_key_env=model.api_key_env,
        context_window_tokens=model.context_window_tokens,
        max_output_tokens=min(output, model.context_window_tokens - 1),
        supports_tools=model.supports_tools,
        tokenizer_model=model.tokenizer_model,
        timeout_seconds=model.timeout_seconds,
        auto_compact_token_limit=catalog.auto_compact_token_limit,
        cost=cost,
        provider_options=options,
    )
    return ModelEntry(spec, connection, 0)


def available_catalog(workspace: Path) -> tuple[Catalog, dict[str, str]]:
    """Read declarations only. Do not load dotenv or modify either configuration store."""
    path, data = os.getenv("RAG_AGENT_MODELS_PATH"), os.getenv("RAG_AGENT_MODELS")
    if path or data:
        override = parse_catalog(Path(path).read_bytes()) if path else Catalog.model_validate_json(data or "")
        return override, dict.fromkeys(override.models, "override")
    catalog = bundled_catalog()
    origins = dict.fromkeys(catalog.models, "builtin")
    home = host_config_dir()
    if not os.getenv("PRAXIS_CONFIG_DIR") and os.getenv("XDG_CONFIG_HOME"):
        home = Path(os.environ["XDG_CONFIG_HOME"]) / "praxis"
    source = Path(os.getenv("PRAXIS_MODEL_REGISTRY_PATH") or home / "models.yaml")
    if not source.is_file():
        return catalog, origins
    source = validate_user_config_path(source, workspace=workspace, worktree=discover_git_worktree(workspace))
    if source.stat().st_nlink != 1:
        raise ValueError("personal configuration must be a single file")
    raw = load_model_yaml(source.read_bytes())
    if not isinstance(raw, dict) or raw.get("version", 1) not in (1, 2):
        raise ValueError("unknown personal model catalog version")
    models = dict(catalog.models)
    fields = {"provider", "provider_name", "protocol", "base_url", "api_key_env", "location"}
    rows = raw.get("models", {})
    connections = raw.get("connections", {})
    if not isinstance(rows, dict) or not isinstance(connections, dict):
        raise ValueError("invalid personal models or connections")
    for alias, row in rows.items():
        if alias in models or not isinstance(row, dict):
            raise ValueError("invalid or duplicate personal model")
        if raw.get("version") == 2:
            connection = connections.get(row.get("connection"))
            if not isinstance(connection, dict) or fields.intersection(row) or not connection.keys() <= fields:
                raise ValueError("invalid connection override")
            row = {**connection, **{k: v for k, v in row.items() if k != "connection"}}
        models[alias] = CatalogModel.model_validate(row)
        origins[alias] = "user"
    default = raw.get("default_model")
    return Catalog(
        models=models,
        default_model=default if default in models else catalog.default_model,
        fallback_model=catalog.fallback_model,
        auto_compact_token_limit=catalog.auto_compact_token_limit,
    ), origins
