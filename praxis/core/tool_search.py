"""Search only the permission-filtered tools of one immutable catalog.

Exact identifiers, namespaces and groups bypass ranking. The inverted index
is built on the first free-text query, never on the model request path.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property

import regex

from praxis.protocol.tool_preview import ToolSelection
from praxis.protocol.tools import Tool, ToolSource

_WORDS = regex.compile(r"(\p{Han}+)|([^\W_\p{Han}]+)")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _terms(text: str) -> Iterator[tuple[str, tuple[str, ...], float]]:
    """Yield a normalized term, optional identifier components and its document weight."""
    for han, word in _WORDS.findall(unicodedata.normalize("NFKC", text)):
        if len(han) > 2:
            # Each Han span shares one word's weight among adjacent pairs.
            pairs = len(han) - 1
            for position in range(pairs):
                yield han[position : position + 2], (), 1 / pairs
        elif han:
            yield han, (), 1
        else:
            # Preserve the whole spelling for case-insensitive queries. A
            # compound identifier also matches its separated components.
            parts = _CAMEL_BOUNDARY.split(word) if not word.islower() and not word.isupper() else ()
            components = tuple(part.casefold() for part in parts) if len(parts) > 1 else ()
            yield word.casefold(), components, 1


def _term_frequencies(text: str) -> dict[str, float]:
    counts: dict[str, float] = defaultdict(float)
    for term, components, weight in _terms(text):
        counts[term] += weight
        for component in components:
            counts[component] += weight
    return counts


def discovery_group(tool: Tool) -> str:
    return tool.discovery_group or tool.overflow_group or ("mcp" if tool.source == ToolSource.MCP else "")


class _BM25Index:
    """Precompute per-term scores for a fixed set of tool definitions."""

    def __init__(self, tools: Mapping[str, Tool]) -> None:
        self.postings: dict[str, dict[str, float]] = defaultdict(dict)
        # Score the two fields separately. A long usage manual should never
        # dilute an identifier match or dominate a concise capability hint.
        labels = {name: f"{name} {discovery_group(tool)} {tool.search_hint}" for name, tool in tools.items()}
        self._add_field(labels, weight=2)
        self._add_field({name: tool.definition.description for name, tool in tools.items()}, weight=1)

    def _add_field(self, documents: Mapping[str, str], *, weight: float) -> None:
        # Repeated descriptions share tokenization, but each tool still counts
        # as a separate document. The cache lives only for this index build.
        by_text = {text: _term_frequencies(text) for text in dict.fromkeys(documents.values())}
        frequencies = {name: by_text[text] for name, text in documents.items()}
        size = len(documents)
        document_frequency = Counter(term for counts in frequencies.values() for term in counts)
        importance = {
            term: weight * math.log1p((size - matches + 0.5) / (matches + 0.5))
            for term, matches in document_frequency.items()
        }
        average = sum(sum(counts.values()) for counts in frequencies.values()) / max(1, size)
        k1, b = 1.2, 0.75
        for name, counts in frequencies.items():
            length = sum(counts.values()) / (average or 1)
            normalization = k1 * (1 - b + b * length)
            for term, frequency in counts.items():
                # Keep partial matches proportional up to one whole word.
                score = importance[term] * frequency * (k1 + 1) / (max(1, frequency) + normalization)
                postings = self.postings[term]
                postings[name] = postings.get(name, 0) + score

    def _required_matches(self, term: str, components: tuple[str, ...]) -> set[str]:
        """A required compound matches its whole spelling or all its components."""
        whole = self.postings.get(term, {})
        if not components:
            return set(whole)
        matches = set(self.postings.get(components[0], {}))
        for part in components[1:]:
            matches.intersection_update(self.postings.get(part, {}))
        matches.update(whole)
        return matches

    def rank(self, query: str) -> list[str]:
        scores: dict[str, float] = defaultdict(float)
        terms: dict[str, None] = {}
        required: set[str] | None = None
        for word in query.split():
            mandatory = word.startswith("+") or "-" in word or "_" in word
            for term, components, _ in _terms(word):
                terms[term] = None
                terms.update(dict.fromkeys(components))
                if mandatory:
                    matches = self._required_matches(term, components)
                    required = matches if required is None else required.intersection(matches)
                    if not required:
                        return []
        for term in terms:
            for name, score in self.postings.get(term, {}).items():
                if required is None or name in required:
                    scores[name] += score
        # Equal scores prefer the first matching query term, then catalog order.
        return sorted(scores, key=scores.__getitem__, reverse=True)


@dataclass(frozen=True)
class Matches:
    names: tuple[str, ...]
    unmatched: tuple[str, ...] = ()


class ToolSearch:
    """Keep direct tools addressable by exact name without ranking them."""

    def __init__(self, optional: Mapping[str, Tool], direct: tuple[str, ...]) -> None:
        self.optional = optional
        groups: dict[str, list[str]] = defaultdict(list)
        for name, tool in optional.items():
            group = discovery_group(tool).casefold()
            groups[group].append(name)
            if tool.source == ToolSource.MCP and group != "mcp":
                groups["mcp"].append(name)
        self._groups = {group: tuple(names) for group, names in groups.items()}
        self._groups["*"] = tuple(optional)
        self._exact = {name: name for name in (*direct, *optional)}
        self._folded: dict[str, str | None] = {}
        for name in self._exact:
            key = name.casefold()
            self._folded[key] = None if key in self._folded else name

    @cached_property
    def _index(self) -> _BM25Index:
        return _BM25Index(self.optional)

    def _lookup(self, name: str) -> str | None:
        return self._exact.get(name) or self._folded.get(name.casefold())

    def page(self, query: str, *, offset: int, limit: int) -> ToolSelection:
        matches = self.search(query)
        end = offset + limit
        names = matches.names[offset:end]
        return ToolSelection(
            next_request=tuple(name for name in names if name in self.optional),
            already_available=tuple(name for name in names if name not in self.optional),
            unmatched=matches.unmatched,
            next_offset=end if end < len(matches.names) else None,
        )

    def search(self, query: str) -> Matches:
        query = query.strip()
        folded = query.casefold()
        if folded.startswith("select:"):
            requested = [part.strip() for part in query[7:].split(",") if part.strip()]
            names, missing = [], []
            for requested_name in requested:
                if name := self._lookup(requested_name):
                    names.append(name)
                else:
                    missing.append(requested_name)
            return Matches(tuple(dict.fromkeys(names)), tuple(dict.fromkeys(missing)))
        if name := self._lookup(query):
            return Matches((name,))
        if "__" in folded:
            return Matches(
                tuple(
                    name
                    for name, tool in self.optional.items()
                    if tool.source == ToolSource.MCP and name.casefold().startswith(folded)
                )
            )
        if folded in self._groups:
            return Matches(self._groups[folded])
        return Matches(tuple(self._index.rank(query)))
