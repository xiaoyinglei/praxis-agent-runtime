"""Fit model requests without changing the published schema of any individual tool."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
from sqlite3 import Connection

from praxis.core.compaction import maybe_compact
from praxis.core.request import PreparedRequest, RequestBuilder
from praxis.core.tool_discovery import StepTools, ToolSearchCache, step_tools
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.retry import ModelFailure
from praxis.store.log import ItemEntry


class ContextCapacityError(Exception):
    """The protected history and remaining definitions do not fit the context window."""


def _wire_digest(request: PreparedRequest) -> str | None:
    wire = request.wire.serialized_json
    return sha256(wire.encode()).hexdigest() if wire else None


def _summary_threshold(
    items: Sequence[Item],
    limit: int,
    *,
    has_window: bool,
    summary_tokens: int,
) -> int:
    """Allow work to accumulate after a partial reduction. A hard limit always takes priority."""
    rounds = 0
    for item in reversed(items):
        if item.kind == ItemKind.MODEL_RESPONSE:
            rounds += 1
        if item.kind == ItemKind.COMPACTION_BOUNDARY:
            last_size = item.payload.get("input_tokens_after")
            if type(last_size) is not int:
                break
            if rounds < 3:
                return last_size + limit
            if has_window:
                return max(limit, last_size + min(limit // 4, summary_tokens))
            break
    return limit


@dataclass(slots=True)
class RequestCapacity:
    """Turn-local compaction progress, including the provider's last observed limit."""

    summary_failures: int = 0
    rejected_wire_digest: str | None = None
    continuation_pending: bool = False
    last_summary_input: int | None = None
    rejected_seqs: frozenset[int] = frozenset()
    overflow_ceiling: int | None = None
    overflow_retries: int = 0
    _compact_catalog: ToolSearchCache = field(default_factory=ToolSearchCache, init=False, repr=False)

    @classmethod
    def restore(cls, items: Sequence[Item]) -> RequestCapacity:
        """Recover summary failures and an unspent continuation from the current Turn."""
        state = cls()
        sampled = False
        for item in reversed(items):
            if item.kind == ItemKind.COMPACTION_BOUNDARY:
                state.continuation_pending = not sampled and not state.summary_failures
                break
            if item.kind == ItemKind.MODEL_RESPONSE or (
                item.kind == ItemKind.MODEL_BUDGET_CLAIM and item.payload.get("purpose") == "sampling"
            ):
                sampled = True
            if item.kind == ItemKind.CONTEXT_DIAGNOSTIC and item.payload.get("reason") == "summary_rejected":
                state.summary_failures += 1
                digest = item.payload.get("wire")
                if state.rejected_wire_digest is None and not sampled and isinstance(digest, str):
                    state.rejected_wire_digest = digest
        return state

    def take_continuation(self) -> bool:
        """Allow only the step immediately following a committed summary to use its reserve."""
        pending = self.continuation_pending
        self.continuation_pending = False
        return pending

    def retry_smaller(self, failure: ModelFailure, request: PreparedRequest) -> bool:
        size = request.input_tokens
        if (
            failure.kind != "context_overflow"
            or failure.output_started
            or size is None
            or size <= 1
            or self.overflow_retries >= 2
        ):
            return False
        self.overflow_retries += 1
        self.overflow_ceiling = size - 1
        self.summary_failures = 0
        return True

    def sampled(self) -> None:
        self.overflow_retries = 0
        self.overflow_ceiling = None

    def _needs_summary(
        self,
        items: Sequence[Item],
        request: PreparedRequest,
        limit: int,
        window: int | None,
        summary_tokens: int,
    ) -> bool:
        size = request.input_tokens
        if size is None:
            return False
        if request.exceeds_window(window):
            return self.last_summary_input is None or size < self.last_summary_input
        if self.last_summary_input is not None or self.summary_failures >= 3:
            return False
        if self.rejected_wire_digest and _wire_digest(request) == self.rejected_wire_digest:
            return False
        return size > _summary_threshold(items, limit, has_window=window is not None, summary_tokens=summary_tokens)

    def _fit_tools(
        self,
        builder: RequestBuilder,
        items: Sequence[Item],
        request: PreparedRequest,
        limit: int | None,
        window: int | None,
    ) -> PreparedRequest:
        """Try a smaller catalog before losing history or a freshly selected definition."""
        request = builder.evict_inactive(items, request, limit, window)
        if builder.deps.tool_mode != "auto" or not request.exceeds_window(window):
            return request
        if not any(tool.overflow_group for tool in request.tools.candidate_tools):
            return request
        compact = step_tools(
            builder.deps.tools,
            builder.permissions,
            "auto",
            builder.work.discoveries,
            cache=self._compact_catalog,
            compact=True,
        )
        if compact.strategy != "compact":
            return request
        smaller = builder.evict_inactive(items, builder.build(items, compact), limit, window)
        if (
            smaller.input_tokens is not None
            and request.input_tokens is not None
            and smaller.input_tokens < request.input_tokens
        ):
            return smaller
        return request

    async def prepare(
        self,
        builder: RequestBuilder,
        tools: StepTools,
        *,
        items: Sequence[Item],
        source_window: Sequence[Item],
        thread_id: str,
        authorize: Callable[[Connection], None] | None,
    ) -> PreparedRequest | None:
        """Return None to take a new snapshot after compaction or a change of protected history."""
        deps, turn_id = builder.deps, builder.work.turn_id
        limit, window = deps.compact_limit_tokens, deps.context_window_tokens
        request = builder.build(items, tools)
        if self.overflow_ceiling is not None:
            limit = min(limit or self.overflow_ceiling, self.overflow_ceiling)
            maximum = self.overflow_ceiling + request.wire.max_output_tokens
            window = min(window or maximum, maximum)
        request = self._fit_tools(builder, items, request, limit, window)
        if limit and self._needs_summary(items, request, limit, window, deps.summary_max_output_tokens):
            self.last_summary_input = request.input_tokens
            urgent = request.exceeds_window(window)
            if authorize is not None:
                deps.store.snapshot(authorize)
            if window is not None:
                limit = min(limit, max(0, window - request.wire.max_output_tokens))
            outcome = await maybe_compact(
                store=deps.store,
                adapter=builder.adapter,
                thread_id=thread_id,
                turn_id=turn_id,
                items=items,
                request=request.wire,
                measured_tokens=request.input_tokens,
                limit_tokens=limit,
                context_window_tokens=window,
                urgent=urgent,
                rejected=self.rejected_seqs,
                summary_max_output_tokens=deps.summary_max_output_tokens,
                summary_prompt_max_chars=deps.summary_prompt_max_chars,
                measure_tokens=deps.measure_tokens,
                measure_replacement=partial(builder.measure_replacement, tools=request.tools),
                classify_failure=deps.classify_failure,
                budget=deps.budget,
                authorize_dispatch=authorize,
                attachment_content=deps.attachment_content,
                model_settings=deps.model_settings,
                source_window=source_window,
                source_through_seq=builder.observed_seq,
                artifacts=deps.artifacts,
            )
            if outcome and outcome.compacted:
                self.summary_failures = 0
                self.rejected_wire_digest = None
                self.rejected_seqs = frozenset()
                self.continuation_pending = True
                return None
            if urgent and not self.rejected_seqs and outcome and outcome.rejected:
                self.rejected_seqs = outcome.rejected
                self.last_summary_input = None
                return None
            if outcome is None or outcome.usage is not None:
                self.summary_failures += 1
                if deps.budget is not None:
                    self.rejected_wire_digest = _wire_digest(request)
                    deps.store.append_items(
                        thread_id,
                        turn_id,
                        [
                            ItemEntry(
                                ItemKind.CONTEXT_DIAGNOSTIC,
                                {
                                    "reason": "summary_rejected",
                                    "wire": self.rejected_wire_digest,
                                    "input_tokens": request.input_tokens,
                                    "urgent": urgent,
                                },
                            ),
                        ],
                    )
                # An unsuccessful summary may still consume an adapter frame.
                request = builder.build(items, request.tools)

        request = builder.fit_remaining(items, request, window)
        if request.exceeds_window(window):
            deps.store.append_items(
                thread_id,
                turn_id,
                [
                    ItemEntry(
                        ItemKind.CONTEXT_DIAGNOSTIC,
                        {
                            "reason": "capacity",
                            "input_tokens": request.input_tokens,
                            "window_tokens": window,
                            "output_reserve": request.wire.max_output_tokens,
                            "published_tools": len(request.wire.tools),
                            "protected_messages": sum(
                                i.kind in (ItemKind.USER_MESSAGE, ItemKind.STEERING) and i.turn_id == turn_id
                                for i in items
                            ),
                        },
                    ),
                ],
            )
            reason = "context_overflow_no_progress" if self.overflow_ceiling is not None else "context_window_exceeded"
            raise ContextCapacityError(reason)
        self.last_summary_input = None
        self.rejected_seqs = frozenset()
        return request
