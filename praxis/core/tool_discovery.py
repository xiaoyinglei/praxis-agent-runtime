"""Derive one model step from the current registry and committed discovery receipts."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import cast

from praxis.core.observations import ToolObservation, effective_observations
from praxis.core.permission import tool_visible, visible_tools
from praxis.core.tool_search import ToolSearch, discovery_group
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json
from praxis.protocol.messages import ToolError
from praxis.protocol.permission import PermissionContext
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tool_preview import ToolAvailability
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    Tool,
    ToolDefinition,
    ToolReturn,
    ToolSource,
    json_schema_input,
)

DISCOVER = "discover_tools"
_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "minLength": 1,
            "maxLength": 512,
            "pattern": r"\S",
            "description": "Tool name, group, or capability. Use * or select:name1,name2.",
        },
        "limit": {"type": "integer", "minimum": 1, "maximum": 5, "default": 5, "description": "Maximum matches."},
        "offset": {"type": "integer", "minimum": 0, "default": 0, "description": "Skip matching tools."},
    },
    "required": ("query",),
    "additionalProperties": False,
}


validate_discovery_input = json_schema_input(_SCHEMA)
_validate_matches = json_schema_input(
    json.loads(Path(__file__).with_name("discover_tools.return.schema.json").read_text(encoding="utf-8"))
)


def index_tools(tools: Sequence[Tool]) -> dict[str, Tool]:
    """Validate names before constructing a registry or changing a live session."""
    indexed: dict[str, Tool] = {}
    for tool in tools:
        name = tool.definition.name
        if name == DISCOVER:
            raise ValueError(f"{name} is reserved for tool discovery")
        if name in indexed:
            origin = "another extra tool" if indexed[name].source == ToolSource.MCP else "a built-in/configured tool"
            raise ValueError(f"tool name {name!r} collides with {origin} of the same name")
        indexed[name] = tool
    return indexed


def registration(tool: Tool) -> dict[str, object]:
    value: dict[str, object] = {
        "definition": tool.definition.to_dict(),
        "source": tool.source.value,
        "implementation": tool.implementation,
        "effects": sorted(effect.value for effect in tool.static_effects),
        "idempotent": tool.idempotent,
        "concurrency_safe": tool.concurrency_safe,
        "timeout_seconds": tool.timeout_seconds,
        "max_model_output_bytes": tool.max_model_output_bytes,
        "cancellation_mode": tool.cancellation_mode.value,
        "interrupt_behavior": tool.interrupt_behavior.value,
    }
    for key, field in (
        ("group", discovery_group(tool)),
        ("search_hint", tool.search_hint),
        ("config_version", tool.approval_binding),
    ):
        if field:
            if key == "config_version" and not re.fullmatch("[0-9a-f]{64}", field):
                field = hashlib.sha256(canonical_json(field).encode()).hexdigest()
            value[key] = field
    return value


def tool_revision(tool: Tool) -> str:
    return hashlib.sha256(canonical_json(registration(tool)).encode()).hexdigest()


def matches_published_revision(basis: Mapping[str, JsonValue], tool: Tool) -> bool:
    catalog = basis.get("tool_versions")
    return isinstance(catalog, Mapping) and catalog.get(tool.definition.name) == tool_revision(tool)


class Discoveries:
    """Turn-local projection. Rebuild from raw Turn items on resume, never from summary text."""

    def __init__(self, turn_id: str, prior: Sequence[Item]) -> None:
        self.loaded: dict[str, str] = {}
        self.last_use: dict[str, int] = {}
        self.fresh: set[str] = set()
        if prior:
            items = [i for i in prior if i.turn_id == turn_id]
            self.observe(items, effective_observations(items, items, after_seq=0))

    def observe(self, items: Sequence[Item], observations: Mapping[int, ToolObservation]) -> None:
        for item in items:
            if item.kind == ItemKind.MODEL_RESPONSE:
                self.fresh.clear()
            observation = observations.get(item.seq)
            if observation is None:
                continue
            name = observation.call.name
            if name in self.loaded:
                self.last_use[name] = item.seq
            if name == DISCOVER:
                self._load(observation)

    def _load(self, observation: ToolObservation) -> None:
        """Only a successful built-in search published in this window can select tools."""
        result = observation.result.payload
        if not observation.builtin or result.get("status") != "ok":
            return
        basis = observation.declaration.payload.get("request")
        if not isinstance(basis, Mapping):
            return
        published = basis.get("tool_versions")
        if not isinstance(published, Mapping) or DISCOVER not in published:
            return
        metadata = result.get("evidence")
        if not isinstance(metadata, Mapping) or not isinstance(selected := metadata.get("tool_versions"), Mapping):
            return
        output = result.get("output")
        if (
            not isinstance(output, (tuple, list))
            or not all(isinstance(n, str) for n in output)
            or len(output) != len(selected)
            or set(output) != set(selected)
        ):
            return
        if not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in selected.values()):
            return
        for name, revision in selected.items():
            if isinstance(name, str) and isinstance(revision, str):
                self.loaded[name] = revision
                self.last_use[name] = observation.result.seq
                self.fresh.add(name)


def _definition_chars(tool: Tool) -> int:
    """Cheap comparison only. Final request sizing uses the selected adapter."""
    definition = tool.definition
    return len(definition.name) + len(definition.model_description) + len(canonical_json(definition.input_schema))


def _discovery_description(tools: Sequence[Tool]) -> str:
    groups: dict[str, list[str]] = {}
    for tool in tools:
        hints = groups.setdefault(discovery_group(tool), [])
        # Server prose belongs to the tool result, never the host prompt.
        if tool.source == ToolSource.BUILTIN and tool.search_hint and tool.search_hint not in hints:
            hints.append(tool.search_hint)
    labels = [f"{key} ({', '.join(hints)})" if hints else key for key, hints in sorted(groups.items())]
    listing = "; ".join(labels)
    if len(listing) > 512:
        listing = listing[:480].rsplit(";", 1)[0] + "; more via * and offset"
    return (
        "Find optional tools and load their definitions for the next request. Query by group, capability, "
        "exact name, select:name1,name2 or * to browse. Use +word to require a term. Limit 1-5, offset for more. "
        "Available: " + listing
    )


def _unavailable(message: str) -> ToolReturn:
    return ToolReturn(error=ToolError("unavailable", message))


class _SearchCatalog:
    """One immutable view of the allowed tools, bound to a discovery approval."""

    def __init__(self, optional: tuple[Tool, ...], direct: tuple[Tool, ...]) -> None:
        self.sources = {tool.definition.name: tool for tool in (*direct, *optional)}
        self.direct = direct
        self.optional = {tool.definition.name: tool for tool in optional}
        self.revisions = {name: tool_revision(tool) for name, tool in self.optional.items()}
        direct_names = tuple(tool.definition.name for tool in direct)
        self.search = ToolSearch(self.optional, direct_names)
        self.catalog: dict[str, JsonValue] = {"direct": direct_names, "on_demand": self.revisions}
        binding = hashlib.sha256(canonical_json(self.catalog).encode()).hexdigest()
        self.tool = Tool(
            definition=ToolDefinition(DISCOVER, _discovery_description(optional), _SCHEMA),
            validate_input=validate_discovery_input,
            run=self.discover,
            static_effects=frozenset(),
            resolve_use=lambda _: ResolvedUse(frozenset(), ()),
            idempotent=True,
            # Commit the discovery receipt before admitting the next call.
            concurrency_safe=False,
            cancellation_mode=CancellationMode.COOPERATIVE,
            interrupt_behavior=InterruptBehavior.CANCEL,
            timeout_seconds=5,
            max_model_output_bytes=8192,
            approval_binding=binding,
            config_snapshot=self.catalog,
        )
        self.saves_space = sum(map(_definition_chars, optional)) > _definition_chars(self.tool)

    async def discover(self, args: Mapping[str, JsonValue], ctx: ToolExecContext) -> ToolReturn:
        if ctx.permissions is None or len(visible_tools(self.sources, ctx.permissions)) != len(self.sources):
            return _unavailable("Catalog changed. Retry with current tools.")
        names = self.search.search(str(args["query"])).names
        offset = cast("int", args.get("offset", 0))
        names = names[offset : offset + cast("int", args.get("limit", 5))]
        selected = {name: tool_revision(self.sources[name]) for name in names}
        if len(selected) != len(names) or any(
            self.revisions.get(name) != version and name not in {t.definition.name for t in self.direct}
            for name, version in selected.items()
        ):
            return _unavailable("Catalog changed. Search again.")
        evidence: dict[str, JsonValue] = {"tool_versions": selected}
        _validate_matches({"output": names, "evidence": evidence})
        return ToolReturn(output=names, evidence=evidence)


class ToolSearchCache:
    """Turn-local single-entry cache. Always filter permissions and activity first."""

    def __init__(self) -> None:
        self._catalog: _SearchCatalog | None = None

    def get(self, optional: tuple[Tool, ...], direct: tuple[Tool, ...]) -> _SearchCatalog:
        current = self._catalog
        sources = (*direct, *optional)
        if (
            current is None
            or len(current.direct) != len(direct)
            or len(current.sources) != len(sources)
            or any(previous is not new for previous, new in zip(current.sources.values(), sources, strict=True))
        ):
            self._catalog = current = _SearchCatalog(optional, direct)
        return current


@dataclass(frozen=True, slots=True)
class StepTools:
    """Dispatch table and proposed model definitions for one step.

    Only the revisions in the final request authorize model calls. An already
    loaded definition remains discoverable and may later be evicted.
    """

    tools_by_name: Mapping[str, Tool]
    candidate_tools: tuple[Tool, ...]
    strategy: str
    search: ToolSearch | None = None
    discoverable_names: frozenset[str] = frozenset()
    eviction_order: tuple[str, ...] = ()
    omitted: tuple[str, ...] = ()

    def describe(self) -> tuple[ToolAvailability, ...]:
        """Explain exposure for the operator. Keep denied definitions out of model output."""
        published = {tool.definition.name for tool in self.candidate_tools}
        rows = []
        for name, tool in self.tools_by_name.items():
            group = discovery_group(tool)
            if name in self.omitted:
                reason = "context_limit"
            elif name in self.discoverable_names:
                reason = "loaded" if name in published else "on_demand"
            elif name not in published:
                reason = "policy_denied"
            elif name == DISCOVER:
                reason = "discovery"
            elif not group or tool.overflow_group and self.strategy != "compact":
                reason = "direct"
            else:
                reason = "active" if self.strategy in ("auto", "compact") else self.strategy
            rows.append(
                ToolAvailability(
                    name,
                    tool.source,
                    group or None,
                    name in published,
                    reason,
                    None if reason == "policy_denied" else tool_revision(tool),
                )
            )
        return tuple(rows)

    def without(self, name: str) -> StepTools:
        """Withdraw one optional definition without changing the dispatch table."""
        if name not in self.discoverable_names or name in self.omitted:
            raise ValueError(f"cannot withdraw {name!r}")
        selected = tuple(tool for tool in self.candidate_tools if tool.definition.name != name)
        if len(selected) == len(self.candidate_tools):
            raise ValueError(f"{name!r} was not published")
        remaining = tuple(other for other in self.eviction_order if other != name)
        return replace(self, candidate_tools=selected, eviction_order=remaining, omitted=(*self.omitted, name))


def step_tools(
    tools: Mapping[str, Tool],
    permissions: PermissionContext,
    mode: str,
    known: Discoveries | None = None,
    *,
    cache: ToolSearchCache | None = None,
    compact: bool = False,
) -> StepTools:
    allowed = visible_tools(tools, permissions)
    if mode == "full":
        return StepTools(MappingProxyType(dict(tools)), tuple(allowed), "full")

    optional, direct = [], []
    for tool in allowed:
        eligible = discovery_group(tool) and (not tool.overflow_group or compact)
        if eligible and not (tool.active and tool.active()):
            optional.append(tool)
        else:
            direct.append(tool)
    if not optional:
        return StepTools(MappingProxyType(dict(tools)), tuple(allowed), "auto")

    optional.sort(key=lambda tool: tool.definition.name)
    catalog = (cache or ToolSearchCache()).get(tuple(optional), tuple(direct))
    if not catalog.saves_space or not tool_visible(catalog.tool, permissions):
        reason = "smaller_inline" if not catalog.saves_space else "discovery_denied"
        return StepTools(MappingProxyType(dict(tools)), tuple(allowed), reason)

    published = [*direct, catalog.tool]
    eviction_order: list[str] = []
    if known is not None:
        loaded = [name for name, rev in known.loaded.items() if catalog.revisions.get(name) == rev]
        published.extend(catalog.optional[name] for name in loaded)
        eviction_order = sorted((name for name in loaded if name not in known.fresh), key=known.last_use.__getitem__)
    return StepTools(
        MappingProxyType({**tools, DISCOVER: catalog.tool}),
        tuple(published),
        strategy="compact" if compact else "auto",
        search=catalog.search,
        discoverable_names=frozenset(catalog.optional),
        eviction_order=tuple(eviction_order),
    )


def restore_step_tools(
    tools: Mapping[str, Tool],
    permissions: PermissionContext,
    mode: str,
    basis: Mapping[str, JsonValue] | None,
) -> StepTools:
    """Rebuild the declared discovery catalog under current policy, without trusting its names."""
    compact = basis is not None and basis.get("compact_tools") is True
    return step_tools(tools, permissions, mode, compact=compact)
