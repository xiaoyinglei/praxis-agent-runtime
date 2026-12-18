"""Derive one model step from the current registry and committed discovery receipts."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from praxis.core.permission import tool_visible, visible_tools
from praxis.protocol.call_history import call_history
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json
from praxis.protocol.permission import PermissionContext
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolContentBlock,
    ToolDefinition,
    ToolResult,
    ToolSource,
    json_schema_input,
)

DISCOVER = "discover_tools"
_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 512},
        "limit": {"type": "integer", "minimum": 1, "maximum": 5},
        "offset": {"type": "integer", "minimum": 0},
    },
    "required": ("query",), "additionalProperties": False,
}


def tool_revision(tool: Tool) -> str:
    definition = tool.definition
    return hashlib.sha256(canonical_json((
        tool.source.value, definition.name, definition.description, definition.input_schema,
        sorted(effect.value for effect in tool.static_effects), tool.idempotent, tool.approval_binding,
    )).encode()).hexdigest()


def same_tool(basis: Mapping[str, JsonValue], tool: Tool) -> bool:
    catalog = basis.get("published")
    return (basis.get("version") == 1 and isinstance(catalog, Mapping)
            and catalog.get(tool.definition.name) == tool_revision(tool))


class Discoveries:
    """Turn-local projection. Rebuild from raw Turn items on resume, never from summary text."""

    def __init__(self, turn_id: str, prior: Sequence[Item]) -> None:
        self.turn_id = turn_id
        self.loaded: dict[str, str] = {}
        self.last_use: dict[str, int] = {}
        self.fresh: set[str] = set()
        self.through = 0
        self.observe(prior)

    def observe(self, items: Sequence[Item]) -> None:
        batch = [i for i in items if i.turn_id == self.turn_id and i.seq > self.through]
        if not batch:
            return
        # Receipts can arrive after a resume or fall across snapshot boundaries.
        source = items if any(i.kind == ItemKind.TOOL_RESULT and (
            type(n := i.payload.get("window_seq")) is not int or n <= self.through
        ) for i in batch) else batch
        history = call_history(source)
        responses = {i.seq: i.payload for i in source if i.kind == ItemKind.MODEL_RESPONSE}
        dispatches = {i.item_id: i.payload for i in source if i.kind == ItemKind.TOOL_CALL}
        for item in batch:
            if item.kind == ItemKind.MODEL_RESPONSE:
                self.fresh.clear()
                continue
            if item.kind != ItemKind.TOOL_RESULT:
                continue
            key = history.owners.get(item.seq)
            if key is None or key not in history.results or history.results[key][0] != item.seq:
                continue
            name = history.declarations[key].name
            if name in self.loaded:
                self.last_use[name] = item.seq
            if name != DISCOVER:
                continue
            result = item.payload
            dispatch = history.dispatches.get(key)
            basis = responses.get(key[1], {}).get("request_basis")
            meta = result.get("metadata")
            if (not dispatch or result.get("dispatch_item_id") != dispatch
                    or dispatches[dispatch].get("source") != "builtin"
                    or result.get("status") != "ok" or result.get("is_error")
                    or not isinstance(basis, Mapping) or basis.get("version") != 1
                    or not isinstance(published := basis.get("published"), Mapping) or DISCOVER not in published
                    or not isinstance(meta, Mapping) or not isinstance(selected := meta.get("selected"), Mapping)):
                continue
            for target, revision in selected.items():
                if isinstance(target, str) and isinstance(revision, str):
                    self.loaded[target] = revision
                    self.last_use[target] = item.seq
                    self.fresh.add(target)
        self.through = batch[-1].seq


def _group(tool: Tool) -> str:
    return tool.discovery_group or ("mcp" if tool.source == ToolSource.MCP else "")


def _match(pool: Mapping[str, Tool], query: str) -> list[str]:
    """Exact selection, group, then weighted name / hint / description matches."""
    folded = {n.casefold(): n for n in pool}
    query = query.casefold()
    if query.startswith("select:"):
        names = (n.strip() for n in query[7:].split(","))
        return list(dict.fromkeys(folded[n] for n in names if n in folded))
    if query in folded:
        return [folded[query]]
    # Namespaced queries select a published prefix, never a fuzzy description.
    if "__" in query:
        return [name for name, tool in pool.items()
                if tool.source == ToolSource.MCP and name.casefold().startswith(query)]
    group = [name for name, t in pool.items() if query in (_group(t).casefold(), "*")
             or (query == "mcp" and t.source == ToolSource.MCP)]
    if group:
        return group
    terms = re.findall(r"\+?[\w-]+", query)
    scored = []
    for name, tool in pool.items():
        parts = re.findall(r"[^\W_]+", name.casefold())
        hints = re.findall(r"[^\W_]+", (_group(tool) + " " + tool.search_hint).casefold())
        description = tool.definition.description.casefold()
        words = set(re.findall(r"[^\W_]+", description))
        score = 0
        for word in terms:
            term = word.removeprefix("+")
            weight = 12 if tool.source == ToolSource.MCP else 10
            if term not in parts:
                weight = weight // 2 if any(term in part for part in parts) else 0
            if term in hints or any(h in term for h in hints if re.search(r"[\u3400-\u9fff]", h)):
                weight += 4
            if term in words or (re.search(r"[\u3400-\u9fff]", term) and term in description):
                weight += 2
            if not weight and word.startswith("+"):
                score = 0
                break
            score += weight
        if score:
            scored.append((-score, name))
    return [name for _, name in sorted(scored)]


def _discovery_tool(pool: Mapping[str, Tool], revisions: Mapping[str, str]) -> Tool:
    # Only host-authored hints and identifiers enter the prompt. Never promote server prose.
    groups: dict[str, list[str]] = {}
    for tool in pool.values():
        hints = groups.setdefault(_group(tool), [])
        if tool.source == ToolSource.BUILTIN and tool.search_hint and tool.search_hint not in hints:
            hints.append(tool.search_hint)
    labels = [f"{key} ({', '.join(hints)})" if hints else key for key, hints in sorted(groups.items())]
    listing = "; ".join(labels)
    if len(listing) > 512:
        listing = listing[:480].rsplit(";", 1)[0] + "; more via * and offset"
    description = (
        "Find optional tools and load matching definitions for the next request. Query by group, capability, "
        "exact name, select:name1,name2 or * to browse. Use +word to require a term. Limit 1-5, offset for more. "
        "Available: " + listing
    )
    binding = hashlib.sha256(canonical_json([
        (n, revisions[n], _group(t), t.search_hint) for n, t in pool.items()
    ]).encode()).hexdigest()

    async def discover(args: Mapping[str, JsonValue], ctx: ToolExecContext) -> ToolResult:
        if ctx.permissions is None or any(not tool_visible(t, ctx.permissions) for t in pool.values()):
            return ToolResult("pending", DISCOVER, status=ResultStatus.ERROR, is_error=True,
                              error_code="unavailable", error_message="Catalog changed. Retry with current tools.")
        matches = _match(pool, str(args["query"]).strip())
        offset, limit = args.get("offset", 0), args.get("limit", 5)
        assert isinstance(offset, int) and isinstance(limit, int)
        names = matches[offset:offset + limit]
        if not names:
            return ToolResult("pending", DISCOVER, status=ResultStatus.ERROR, is_error=True,
                              error_code="unavailable", error_message="No matching tools. Try a group or * to browse.")
        body: dict[str, JsonValue] = {
            "next_request": tuple({"name": n, "purpose": pool[n].definition.description[:160]} for n in names),
        }
        if offset + limit < len(matches):
            body["next_offset"] = offset + limit
        return ToolResult("pending", DISCOVER, (ToolContentBlock("text", {"text": canonical_json(body)}),),
                          metadata={"selected": {n: revisions[n] for n in names}})

    return Tool(
        ToolDefinition(DISCOVER, description, _SCHEMA), json_schema_input(_SCHEMA), discover,
        frozenset(), lambda _: ResolvedUse(frozenset(), ()), idempotent=True, concurrency_safe=False,
        cancellation_mode=CancellationMode.COOPERATIVE, interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=5, max_model_output_bytes=8192, approval_binding=binding,
    )


@dataclass(frozen=True, slots=True)
class StepTools:
    execution: Mapping[str, Tool]
    published: tuple[Tool, ...]
    deferred: frozenset[str]
    removable: tuple[str, ...]


def _size(tool: Tool) -> int:
    d = tool.definition
    return len(d.name) + len(d.description) + len(canonical_json(d.input_schema))


def step_tools(
    tools: Mapping[str, Tool], permissions: PermissionContext, mode: str, known: Discoveries | None = None,
) -> StepTools:
    """Keep the execution registry intact. A model call also needs its original published revision."""
    allowed = visible_tools(tools, permissions)
    direct = StepTools(MappingProxyType(dict(tools)), tuple(allowed), frozenset(), ())
    if mode == "full":
        return direct
    pool = {t.definition.name: t for t in sorted(allowed, key=lambda t: t.definition.name)
            if _group(t) and not (t.active and t.active())}
    if not pool:
        return direct
    revisions = {n: tool_revision(t) for n, t in pool.items()}
    search = _discovery_tool(pool, revisions)
    if not tool_visible(search, permissions) or sum(map(_size, pool.values())) <= _size(search):
        return direct
    published = [t for t in allowed if t.definition.name not in pool]
    published.append(search)
    removable: list[str] = []
    if known is not None:
        loaded = [n for n, rev in known.loaded.items() if revisions.get(n) == rev]
        published.extend(pool[n] for n in loaded)
        removable = sorted((n for n in loaded if n not in known.fresh), key=known.last_use.__getitem__)
    return StepTools(MappingProxyType({**tools, DISCOVER: search}), tuple(published),
                     frozenset(pool), tuple(removable))
