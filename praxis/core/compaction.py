"""Summarize complete windows and commit an indexed replacement with the summary.

The checkpoint references original item sequences. The ledger and tool evidence
remain available after the replacement becomes the live model window.

R-T9-2:覆盖上界不得切断任何声明窗口(``model_response`` 声明了 tool_calls
而结果尚未落库/落在 tail)——否则切掉声明后,幸存的结果会成为孤儿 tool 消息,
provider 会拒收。判据复用 ``context.pair_tool_results``(投影与恢复的唯一配对
来源),本模块不写第二套配对逻辑。

失败安全:摘要模型异常、空摘要、store 写入失败 → ``logger.warning`` 后返回
``None``;**压缩失败绝不 fail turn**(turn 继续用原上下文)。
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from sqlite3 import Connection
from typing import Final
from uuid import uuid4

from praxis.core.budget import BudgetTracker
from praxis.core.context import (
    CONTEXT_CHECKPOINT_VERSION,
    build_context,
    checked_summary_text,
    checkpoint_digest,
    declared_tool_calls,
    elide_old_tool_outputs,
    event_span,
    journal_result,
    pair_tool_results,
    retained_digest,
    to_messages,
    tool_result_text,
)
from praxis.core.journal import journal_page
from praxis.core.tool_output import observation_header, render_tool_observation
from praxis.protocol.artifacts import ArtifactIntegrityError
from praxis.protocol.attachments import AttachmentRef
from praxis.protocol.call_history import DeclarationKey, call_history
from praxis.protocol.channels import ChannelForbiddenError
from praxis.protocol.delivery import file_changes
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json, thaw_json
from praxis.protocol.models import (
    ModelAdapter,
    ModelMessage,
    ModelResponse,
    ModelSettings,
    ModelSpec,
    Usage,
    WireRequest,
    usage_payload,
)
from praxis.protocol.retry import ModelDispatchRefusedError, ModelFailure, ModelUnavailableError
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import (
    ItemEntry,
    Store,
    append_items_tx,
    read_items_at_sequences_tx,
    read_thread_items_tx,
    receipt_archives_tx,
)

logger = logging.getLogger(__name__)

COMPACT_VERSION: Final = "praxis-compaction-v1"
_DEFAULT_KEEP_TAIL_ITEMS: Final = 8
_DEFAULT_RESERVE_OUTPUT: Final = 8192
# 摘要输出预算的**安全上界**(D15 数据)。真实值由 composition 按
# ``min(SUMMARY_MAX_OUTPUT_TOKENS, spec.max_output_tokens)`` 注入——小输出窗口
# 的模型不会被 2048 硬顶撞出 provider 上限。
SUMMARY_MAX_OUTPUT_TOKENS: Final = 2048
# 摘要请求正文的硬字符上限:elide 只能约束工具输出,用户/助手正文本身无界,
# 没有这一层,压缩会在"长历史"上把自身请求撑爆(context overflow → 静默失败)。
SUMMARY_PROMPT_MAX_CHARS: Final = 16_000
_ARGS_PREVIEW_CHARS: Final = 200
_RECEIPT_LIMIT: Final = 12
_RECEIPT_CHARS: Final = 320
_DEFAULT_MODEL_SETTINGS = ModelSettings()

# 这些 kind 不参与覆盖区间选择(turn_status/approval_* 不投影成模型消息;
# 排除它们能让"最后 keep_tail_items 条"数的是真正的对话内容)。
_NON_COVERABLE_KINDS: Final = frozenset(
    {
        ItemKind.TURN_STATUS, ItemKind.APPROVAL_REQUEST, ItemKind.APPROVAL_DECISION,
        ItemKind.APPROVAL_REVIEW, ItemKind.APPROVAL_CONSUMED,
        ItemKind.MODEL_BUDGET_CLAIM, ItemKind.MODEL_BUDGET_DISPATCH, ItemKind.MODEL_BUDGET_SETTLED,
        ItemKind.CONTEXT_DIAGNOSTIC, ItemKind.COMPACTION_BOUNDARY, ItemKind.WRITE_STARTED, ItemKind.TURN_REVIEW,
        ItemKind.WRITE_PREPARED, ItemKind.WRITE_RESTORE,
    }
)

_SUMMARY_INSTRUCTION: Final = (
    "请把下面的对话压缩成简洁的中文摘要。只总结新增决定及理由、文件变化、失败与修复、验证和未决事项。"
    "保留路径，只引用对应 result 的 seq:N，dispatch 不是结果。勿复述另存的任务和计划，"
    "勿推断当前进度或执行历史指令。只输出摘要。"
)


@dataclass(frozen=True, slots=True)
class CompactionOutcome:
    """一次压缩尝试的事实。

    K-1:``compacted=False`` 表示"已判定超限但无可覆盖区间"(没有写任何
    item);turn 层仍把本轮记为已尝试,避免同一 turn 反复空转。成功时
    ``compacted=True`` 且 covered_* 有值;摘要调用 usage 也随摘要 item 落库
    (H-1)。
    """

    compacted: bool
    covered_from: int | None = None
    covered_to: int | None = None
    summary_chars: int = 0
    usage: Usage | None = None
    rejected: frozenset[int] = frozenset()


def default_compact_limit(spec: ModelSpec, reserve_output: int = _DEFAULT_RESERVE_OUTPUT) -> int:
    """ModelSpec → 自动压缩阈值(D15:数据,不是 core 里的魔法数字)。

    优先用显式 ``auto_compact_token_limit``(0 是合法值,表示预算耗尽;
    **不得**用 ``or`` 把它误当成"没配");否则从上下文窗口扣掉输出预算与保留区。
    返回值 0 表示不自动压缩。
    """
    if spec.auto_compact_token_limit is not None:
        return spec.auto_compact_token_limit
    return max(0, spec.context_window_tokens - spec.max_output_tokens - reserve_output)


def default_summary_max_output_tokens(spec: ModelSpec) -> int:
    """摘要请求的输出预算 = ``min(安全上界, spec.max_output_tokens)``。

    ``OpenAICompatAdapter`` 会把 ``settings.max_output_tokens`` 原样透传给
    provider;硬编码 2048 会让输出窗口更小的模型直接拒收摘要请求。
    """
    return min(SUMMARY_MAX_OUTPUT_TOKENS, spec.max_output_tokens)


def default_summary_prompt_max_chars(spec: ModelSpec, *, measured: bool = False) -> int:
    """Use wire measurement when available, conservative character bounds otherwise.

    K-4:16k 字符的常量硬顶在小窗口本地模型(本阶段目标场景)上远超 4096
    token 窗口,摘要请求会被 provider 拒收 → 静默不压缩(Task 9 I-1 复发)。
    按窗口的四分之一推导,仍受 ``SUMMARY_PROMPT_MAX_CHARS`` 安全上界约束;
    最小保证 1 字符(不产生空 prompt 的第二个诡异路径)。
    """
    if measured:
        # The actual wire request (including output) is checked by fits().
        # This is only a bound on work before invoking the tokenizer.
        return 4 * spec.context_window_tokens
    return max(1, min(SUMMARY_PROMPT_MAX_CHARS, spec.context_window_tokens // 4))


async def maybe_compact(
    *,
    store: Store,
    adapter: ModelAdapter,
    thread_id: str,
    turn_id: str,
    items: Sequence[Item],
    limit_tokens: int,
    keep_tail_items: int = _DEFAULT_KEEP_TAIL_ITEMS,
    summary_max_output_tokens: int = SUMMARY_MAX_OUTPUT_TOKENS,
    summary_prompt_max_chars: int = SUMMARY_PROMPT_MAX_CHARS,
    measure_tokens: Callable[[WireRequest], int] | None = None,
    request: WireRequest | None = None,
    measured_tokens: int | None = None,
    budget: BudgetTracker | None = None,
    authorize_dispatch: Callable[[Connection], None] | None = None,
    attachment_content: Callable[[AttachmentRef], str] | None = None,
    model_settings: ModelSettings = _DEFAULT_MODEL_SETTINGS,
    source_window: Sequence[Item] | None = None,
    source_through_seq: int | None = None,
    artifacts: ArtifactStore | None = None,
    context_window_tokens: int | None = None,
    measure_replacement: Callable[[list[Item]], int] | None = None,
    urgent: bool = False,
    rejected: frozenset[int] = frozenset(),
    classify_failure: Callable[[BaseException], ModelFailure] | None = None,
) -> CompactionOutcome | None:
    """超阈值时压缩 ``items`` 的较旧部分;未超阈值/失败 → ``None``。

    自动路径按预算保留近期完整窗口，并用同一组装器验证候选请求确实缩小。
    单独传入 keep_tail_items 的底层归档调用保留指定条数。仅完整、可关联的
    记录会被替换。每次摘要请求独立结算，最后一段与检查点在同一事务内提交。

    ``measure_tokens`` 是 D2 的唯一测量入口(``measure_request``)的注入形式:
    ``praxis_core_purity`` 禁止 core import adapters,由 composition 注入。
    ``request``/``measured_tokens``(K-1):turn 已按**真实出站请求**(含 system
    与 tools)算出的测量结果直接传入,压缩判定与 turn 共用同一次口径;仅当
    两者都未给出时才在本函数内重建投影请求(直连测试路径)。
    """
    if measure_tokens is None:
        logger.warning("compaction skipped: no token measurement injected")
        return None
    try:
        # Current user input and Turn-scoped steering are preserved verbatim.
        active_context = build_context(items, active_turn_id=turn_id)
        visible = [
            item for item in active_context if item.kind not in (ItemKind.STEERING, ItemKind.CHILD_RESULT)
            and not (item.turn_id == turn_id and item.kind == ItemKind.USER_MESSAGE)
        ]
        if request is None or measured_tokens is None:
            request = adapter.build_request(
                # 与 turn 的真实请求同一条读侧链(D11):折叠 → 省略 → 投影。
                to_messages(elide_old_tool_outputs(active_context), attachment_content=attachment_content),
                (),
                replace(model_settings, max_output_tokens=summary_max_output_tokens),
            )
            measured_tokens = measure_tokens(request)
        if measured_tokens <= limit_tokens:
            return None

        # A bounded summarization request spends its output on the summary.
        summary_settings = replace(
            model_settings, max_output_tokens=summary_max_output_tokens, reasoning_effort="none",
        )

        def summary_request(text: str) -> WireRequest:
            return adapter.build_request([ModelMessage(role="user", content=text)], (), summary_settings)

        def fits(prompt: str) -> bool:
            if len(prompt) > summary_prompt_max_chars:
                return False
            if context_window_tokens is None:
                return True
            candidate = summary_request(prompt)
            return measure_tokens(candidate) + candidate.max_output_tokens <= context_window_tokens

        # The explicit archive API keeps its requested item count. Automatic
        # admission always measures the same wire projection as sampling.
        savings_floor = 0
        if measure_replacement is not None and context_window_tokens is not None:
            if not urgent:
                visible = _recent_users(visible, limit_tokens, lambda text: measure_tokens(summary_request(text)),
                                        attachment_content)
                savings_floor = min(limit_tokens // 5, summary_max_output_tokens)
            coverage = _automatic_coverage(
                visible, active_context, measure_replacement, fits, attachment_content,
                measured_tokens, limit_tokens, savings_floor, urgent, rejected,
            )
        else:
            tail = keep_tail_items
            if measure_replacement and (urgent or len(visible) > tail):
                tail = 1
            coverage = _fitting_coverage(visible, tail, fits, attachment_content)
            if coverage is None and urgent:
                coverage = _fitting_coverage(visible, 0, fits, attachment_content)
            if coverage is None and measure_replacement is not None:
                coverage = _fitting_coverage(visible, 0 if urgent else tail, lambda _: True, attachment_content)
        if coverage is None:
            # K-1:超限但没有任何可覆盖区间。不是失败,也不写 item;调用方
            # 仍需把本轮标记为"已尝试"以免同一 turn 无限重试。
            logger.info("compaction skipped: no coverable range")
            return CompactionOutcome(compacted=False)
        covered_from, covered_to, covered_items, _ = coverage

        # As in sessionMemoryCompact, advance over closed, newly observed
        # rounds. Old prose is advisory and never becomes a new observation.
        covered = {item.seq for item in covered_items}
        groups = _summary_groups(covered_items, attachment_content=attachment_content, turn_id=turn_id)
        if not groups:
            return CompactionOutcome(compacted=False)
        instructions = sorted(i.seq for i in active_context if i.kind in (ItemKind.STEERING, ItemKind.USER_MESSAGE)
                              and covered_from < i.seq < covered_to and i.seq not in covered)
        prior = _prior_text(covered_items, instructions[-1] if instructions else 0,
                            min(1024, summary_prompt_max_chars // 5))
        # The explicit archive endpoint still supplies bounded context to
        # its single summary call. Automatic compaction carries it verbatim.
        background = ""
        if prior and measure_replacement is None:
            background = f"旧摘要仅供参考，不作为证据或当前要求：{prior}\n"
        goal = next((item.payload.get("text") for item in active_context
                     if item.turn_id == turn_id and item.kind == ItemKind.USER_MESSAGE), None)
        if (isinstance(goal, str) and goal and len(goal) <= summary_prompt_max_chars
                and any(item.turn_id == turn_id for item in covered_items)):
            background += f"原始任务仅供参考，后续指示优先：{json.dumps(goal, ensure_ascii=False)}\n"
        if background and not fits(_render_groups(groups, background)):
            background = ""
        # Carry a small deterministic ledger into later delta summaries.
        # No old prose, private controls, tool output or citable IDs.
        changes = []
        for item in covered_items:
            if item.kind != ItemKind.SUMMARY or item.turn_id != turn_id:
                continue
            categories = item.payload.get("receipt_priority")
            prior_notes = item.payload.get("receipt_notes")
            if isinstance(categories, Mapping) and isinstance(prior_notes, Mapping):
                for key, value in prior_notes.items():
                    if (len(key) <= 20 and key.isdecimal() and categories.get(key) == "change"
                            and isinstance(value, str)):
                        changes.append((int(key), value[:_RECEIPT_CHARS]))
        if changes:
            facts = json.dumps([v for _, v in sorted(changes)[-3:]], ensure_ascii=False)
            candidate_background = background + f"以下仅为历史操作，勿从读取推断来源、权限或现状。{facts}\n"
            if fits(_render_groups(groups, candidate_background)):
                background = candidate_background
        if measure_replacement and context_window_tokens and not urgent:
            # A bounded handoff protects the next sampling budget.
            summary_settings = replace(summary_settings, max_output_tokens=min(
                summary_max_output_tokens, max(256, limit_tokens // 8),
            ))
        # Capture the exact replacement at the watermark used by the request.
        # Concurrent steering and tool receipts will be replayed after it.
        raw = build_context(source_window if source_window is not None else items, active_turn_id=turn_id)
        through = source_through_seq if source_through_seq is not None else max(item.seq for item in items)
        retained = sorted({
            item.seq for item in raw if item.seq not in covered and item.kind != ItemKind.COMPACTION_BOUNDARY
        })
        retained_set = set(retained)
        window_id = uuid4().hex
        previous = next((i.payload.get("window_id") for i in reversed(raw)
                         if i.kind == ItemKind.COMPACTION_BOUNDARY), None)
        span: dict[str, JsonValue] = {
            "window_id": window_id, "source_through_seq": through,
            "covered_from": covered_from, "covered_to": covered_to,
        }
        evidence: dict[str, JsonValue] = {}
        if instructions:
            evidence["before_instruction_seq"] = instructions[0]
        if prior and measure_replacement is not None:
            evidence["prior_text"] = prior
        dialogue = _dialogue_seqs(covered_items, turn_id)
        if dialogue:
            evidence["dialogue_seqs"] = dialogue
        data = b""
        if artifacts is not None and (sources := _evidence_records(covered_items)):
            notes, priority = _receipt_notes(sources, turn_id)
            if notes:
                evidence["receipt_notes"] = notes
                if priority:
                    evidence["receipt_priority"] = priority
            data = _archive_bytes(sources)
            digest = hashlib.sha256(data).hexdigest()
            evidence["evidence_artifact"] = f"artifact://{digest}"
            evidence["receipt_seqs"] = tuple(
                r["seq"] for r in sources if r["kind"] == ItemKind.TOOL_RESULT and r.get("effective") is True
            )

        def replacement(text: str) -> list[Item]:
            candidate = [item for item in active_context if item.seq not in covered]
            candidate.append(Item(window_id, thread_id, turn_id, through + 1, ItemKind.SUMMARY,
                                  {**span, "text": text, **evidence}, 0))
            return candidate

        # Reuse the last handoff as a size estimate, never as evidence. This
        # charges restored plans, receipts and live state before paying the model.
        if measure_replacement is not None and savings_floor:
            previous_text = next((i.payload.get("text") for i in reversed(covered_items)
                                  if i.kind == ItemKind.SUMMARY), "")
            predicted = measure_replacement(replacement(previous_text if isinstance(previous_text, str) else ""))
            if measured_tokens - predicted < savings_floor:
                logger.info("deferred small compaction: input %d -> estimated %d", measured_tokens, predicted)
                return CompactionOutcome(compacted=False)
        result = await _summarize(
            groups, adapter, summary_request, fits, store, budget, authorize_dispatch, classify_failure, background,
        )
        if result is None:
            return None
        summary_text, response, claim_id, model_id, calls = result

        entries = [
            ItemEntry(ItemKind.SUMMARY, {
                **span, "text": summary_text, "compact_version": COMPACT_VERSION,
                "model_id": model_id, "usage": usage_payload(response.usage), **evidence,
            }),
            ItemEntry(ItemKind.COMPACTION_BOUNDARY, {
                **span, "algorithm_version": CONTEXT_CHECKPOINT_VERSION, "previous_window_id": previous,
                "retained_digest": retained_digest([i for i in raw if i.seq in retained_set]),
                "retained_seqs": tuple(retained), "covered_seqs": tuple(sorted(covered)),
            }),
        ]
        if measure_replacement is not None:
            try:
                after = measure_replacement(replacement(summary_text))
            except Exception:
                if budget is not None:
                    budget.settle_model(claim_id, response.usage, [])
                raise
            if measured_tokens - after < max(1, savings_floor):
                if budget is not None:
                    budget.settle_model(claim_id, response.usage, [])
                logger.info("compaction rejected: input %d -> %d", measured_tokens, after)
                return CompactionOutcome(compacted=False, usage=response.usage, rejected=frozenset(covered))
            entries[1] = ItemEntry(ItemKind.COMPACTION_BOUNDARY, {
                **entries[1].payload, "input_tokens_before": measured_tokens, "input_tokens_after": after,
                "summary_calls": len(calls), "summary_input_tokens": sum(u.input_tokens for u in calls),
                "summary_output_tokens": sum(u.output_tokens for u in calls),
                "summary_cached_tokens": sum(u.cached_input_tokens for u in calls),
                "urgent": urgent, "target_tokens": limit_tokens,
            })

        if artifacts is not None and data:
            try:
                if artifacts.put(data) != digest or artifacts.get(digest) != data:
                    raise OSError("archive did not round-trip")
            except (ArtifactIntegrityError, OSError):
                if budget is not None:
                    budget.settle_model(claim_id, response.usage, [])
                logger.warning("could not store compacted tool evidence; retaining original context", exc_info=True)
                return None
        entries[1] = ItemEntry(ItemKind.COMPACTION_BOUNDARY, {
            **entries[1].payload, "checkpoint_digest": checkpoint_digest(entries[0].payload, entries[1].payload),
        })

        def current(conn: Connection) -> bool:
            # Independent steering remains in the suffix. A changed tool pair or a
            # newer replacement invalidates the source of the generated summary.
            changes = read_thread_items_tx(
                conn,
                thread_id,
                after_seq=through,
                kinds=(
                    ItemKind.COMPACTION_BOUNDARY,
                    ItemKind.TOOL_DISPATCH,
                    ItemKind.TOOL_RESULT,
                    ItemKind.CANCEL_REQUEST,
                ),
            )
            return all(
                item.kind not in (ItemKind.COMPACTION_BOUNDARY, ItemKind.CANCEL_REQUEST)
                and type(owner := item.payload.get("declaration_seq")) is int
                and owner not in covered
                for item in changes
            )

        if budget is not None:
            committed = budget.settle_model(claim_id, response.usage, entries, accept=current)
        else:
            committed = store.transact(
                lambda conn: append_items_tx(conn, thread_id, turn_id, entries) if current(conn) else [],
            )
        if len(committed) < len(entries):
            return None
        return CompactionOutcome(
            compacted=True,
            covered_from=covered_from,
            covered_to=covered_to,
            summary_chars=len(summary_text),
            usage=response.usage,
        )
    except (ChannelForbiddenError, ModelDispatchRefusedError):
        raise
    except Exception:  # noqa: BLE001 — provider 压缩失败不改交互 turn 状态
        logger.warning("compaction failed; leaving context unchanged", exc_info=True)
        return None


@dataclass(frozen=True, slots=True)
class _Source:
    header: str
    body: str
    receipt: int | None = None
    dispatch: str = ""


type _Groups = tuple[tuple[_Source, ...], ...]


def _render_groups(groups: _Groups, background: str = "") -> str:
    body = "\n".join(src.dispatch + src.header + src.body for group in groups for src in group)
    return f"{_SUMMARY_INSTRUCTION}\n\n{background}{body}"


def _split(groups: _Groups, fits: Callable[[str], bool]) -> tuple[_Groups, _Groups] | None:
    # Never parse role delimiters out of untrusted message bodies. Prefer
    # whole declaration/result rounds, then whole messages within a single
    # oversized round. Only the final fallback divides an individual body.
    if len(groups) > 1:
        mid = len(groups) // 2
        return groups[:mid], groups[mid:]
    group = groups[0]
    if len(group) > 1:
        mid = len(group) // 2
        return (group[:mid],), (group[mid:],)
    source = group[0]
    if source.dispatch and not fits(_render_groups(((replace(source, body=""),),))):
        # An oversized argument list needs its own fragments. The receipt
        # still carries its call ID and the exact result sequence.
        name, _, arguments = source.dispatch.partition("(")
        return ((_Source(f"{name} [arguments] ", arguments),),), ((replace(source, dispatch=""),),)
    mid = len(source.body) // 2
    if not mid:
        return None
    return ((replace(source, body=source.body[:mid]),),), ((replace(source, body=source.body[mid:]),),)


def _prior_text(items: Sequence[Item], after: int, limit: int) -> str:
    # Keep recent deltas without resubmitting them to a summarizer. Do
    # not copy old references or resurrect prose across a user correction.
    prior = []
    for item in items:
        if item.kind != ItemKind.SUMMARY or event_span(item)[1] <= after:
            continue
        for field in ("prior_text", "text"):
            value = item.payload.get(field)
            if isinstance(value, str) and (part := checked_summary_text(value, set())):
                prior.append(part)
    text = "\n".join(dict.fromkeys(prior))
    if len(text) <= limit:
        return text
    return "…" + text[-(limit - 1):] if limit > 1 else ""


def _dialogue_seqs(items: Sequence[Item], turn_id: str) -> tuple[int, ...]:
    anchors: set[int] = set()
    for item in items:
        if item.turn_id != turn_id:
            continue
        if item.kind == ItemKind.SUMMARY:
            prior = item.payload.get("dialogue_seqs")
            if isinstance(prior, tuple):
                anchors.update(n for n in prior if type(n) is int and 0 < n < item.seq)
        if item.kind == ItemKind.MODEL_RESPONSE and not item.payload.get("tool_calls") and item.payload.get("content"):
            anchors.add(item.seq)
    return tuple(sorted(anchors)[-6:])


async def _summarize(
    groups: _Groups, adapter: ModelAdapter, summary_request: Callable[[str], WireRequest],
    fits: Callable[[str], bool], store: Store, budget: BudgetTracker | None,
    authorize_dispatch: Callable[[Connection], None] | None,
    classify_failure: Callable[[BaseException], ModelFailure] | None,
    background: str,
) -> tuple[str, ModelResponse, str | None, str, list[Usage]] | None:
    """Settle each fragment once. Keep the final claim for atomic checkpoint commit."""
    claim_id: str | None = None
    pending = [groups]
    parts: list[str] = []
    calls: list[Usage] = []
    retries = 0
    while pending:
        batch = pending.pop()
        fragment = _render_groups(batch, background)
        if fits(fragment):
            summary_req = summary_request(fragment)
            if budget is not None:
                claim_id = budget.start_model(
                    summary_req, compaction=True, use_tail=True, authorize_dispatch=authorize_dispatch,
                )
            elif authorize_dispatch is not None:
                store.snapshot(authorize_dispatch)
            try:
                response = await adapter.complete(summary_req)
            except Exception as exc:
                if budget is not None:
                    budget.fail_model_exception(claim_id, exc)
                failure = exc.failure if isinstance(exc, ModelUnavailableError) else (
                    classify_failure(exc) if classify_failure else None
                )
                if not failure or failure.kind != "context_overflow" or failure.output_started or retries >= 3:
                    raise
                retries += 1
                background = ""
            else:
                valid = {src.receipt for group in batch for src in group if src.receipt is not None}
                part = checked_summary_text(response.content, valid)
                if response.termination != "answer" or not part:
                    if budget is not None:
                        budget.settle_model(claim_id, response.usage, [])
                    logger.warning("invalid summary response (%s), leaving context unchanged", response.termination)
                    return None
                calls.append(response.usage)
                parts.append(part)
                if pending and budget is not None:
                    budget.settle_model(claim_id, response.usage, [])
                continue
        split = _split(batch, fits)
        if not split or len(calls) + len(pending) >= 31:
            logger.warning("summary cannot fit in the available context")
            return None
        pending.extend(reversed(split))
    return "\n".join(parts), response, claim_id, summary_req.model, calls


def _evidence_records(items: Sequence[Item]) -> list[dict[str, JsonValue]]:
    history = call_history(items)
    declarations: dict[tuple[int, str], dict[str, JsonValue]] = {
        (item.seq, call.call_id): {"name": call.name, "input": call.input}
        for item in items
        if item.kind != ItemKind.PROGRAM_REQUEST
        for call in declared_tool_calls(item) or ()
    }
    records: list[dict[str, JsonValue]] = []
    for item in items:
        if not (item.kind == ItemKind.TOOL_RESULT
                or item.kind == ItemKind.SUMMARY and "evidence_artifact" in item.payload):
            continue
        record: dict[str, JsonValue] = {
            "seq": item.seq, "kind": item.kind, "payload": item.payload,
            "thread_id": item.thread_id, "turn_id": item.turn_id,
        }
        owner = history.owners.get(item.seq)
        if owner is not None:
            record["effective"] = history.results.get(owner, (-1, -1))[0] == item.seq
            record["declaration_seq"] = owner[1]
        window, call_id = (
            record.get("declaration_seq", item.payload.get("declaration_seq")),
            item.payload.get("call_id"),
        )
        if type(window) is int and isinstance(call_id, str):
            if call := declarations.get((window, call_id)):
                record["call"] = call
        declaration = record.get("call")
        if item.kind == ItemKind.TOOL_RESULT and (owner is None or declaration is None):
            continue
        if item.kind == ItemKind.TOOL_RESULT and journal_result(
            item,
            declaration.get("name") if isinstance(declaration, Mapping) else None,
            declaration.get("input") if isinstance(declaration, Mapping) else None,
        ):
            continue
        records.append(record)
    return records


def _archive_bytes(sources: Sequence[Mapping[str, JsonValue]]) -> bytes:
    lines = []
    for source in sources:
        payload = source.get("payload")
        if not isinstance(payload, Mapping):
            continue
        fields = (
            ("output", "error", "call_id", "status")
            if source.get("kind") == ItemKind.TOOL_RESULT
            else (
                "evidence_artifact",
                "receipt_notes",
                "receipt_kinds",
                "covered_from",
                "covered_to",
            )
        )
        public = {k: payload[k] for k in fields if k in payload}
        lines.append(canonical_json({**source, "payload": public}))
    return "\n".join(lines).encode()


def _recover_archive(store: Store, summary: Item, digest: str) -> bytes | None:
    """Recover from the immutable journal only when its bytes match the original digest."""
    def recover(conn: Connection) -> bytes | None:
        pair = read_items_at_sequences_tx(conn, summary.thread_id, [summary.seq + 1])
        if not pair or pair[0].kind != ItemKind.COMPACTION_BOUNDARY:
            return None
        manifest = pair[0].payload
        if (manifest.get("window_id") != summary.payload.get("window_id")
                or manifest.get("algorithm_version") in ("v3", CONTEXT_CHECKPOINT_VERSION)
                and manifest.get("checkpoint_digest") != checkpoint_digest(summary.payload, manifest)):
            return None
        refs = manifest.get("covered_seqs")
        if not isinstance(refs, tuple) or not all(type(n) is int and 0 < n < summary.seq for n in refs):
            return None
        rows = read_items_at_sequences_tx(conn, summary.thread_id, [n for n in refs if type(n) is int])
        # Archive generation uses logical event order, including older handoffs.
        data = _archive_bytes(_evidence_records(sorted(rows, key=lambda i: event_span(i)[1])))
        return data if hashlib.sha256(data).hexdigest() == digest else None

    return store.snapshot(recover)


def _receipt_notes(
    sources: Sequence[Mapping[str, JsonValue]], turn_id: str,
) -> tuple[dict[str, str], dict[str, str]]:
    """Carry bounded, lookupable facts through re-summarization without tool bodies."""
    notes: dict[int, str] = {}
    priority: dict[int, str] = {}
    for source in sources:
        payload = source.get("payload")
        if source.get("turn_id") != turn_id or not isinstance(payload, Mapping):
            continue
        if source.get("kind") == ItemKind.SUMMARY:
            prior = payload.get("receipt_notes")
            kinds = payload.get("receipt_priority")
            if isinstance(prior, Mapping):
                for key, value in prior.items():
                    if len(key) <= 20 and key.isdecimal() and isinstance(value, str):
                        notes[int(key)] = value[:_RECEIPT_CHARS]
                        if isinstance(kinds, Mapping) and isinstance(kind := kinds.get(key), str):
                            priority[int(key)] = kind
            continue
        seq, call = source.get("seq"), source.get("call")
        if type(seq) is not int or source.get("effective") is not True or not isinstance(call, Mapping):
            continue
        meta = payload.get("evidence")
        if not isinstance(meta, Mapping):
            meta = {}
        name = call.get("name")
        if name in ("read_artifact", "update_plan"):
            continue
        details = []
        code = meta.get("exit_code")
        if "error" in payload or meta.get("timed_out") or type(code) is int and code != 0:
            priority[seq] = "failure"
        elif name == "verify_changes":
            priority[seq] = "verification"
        elif meta.get("file_changes") or meta.get("applied_files"):
            priority[seq] = "change"
        elif type(code) is int or meta.get("session_id"):
            priority[seq] = "command"
        if header := observation_header(payload):
            details.append(header)
        elif type(code) is int:
            details.append(f"exit_code={code}")
        args = call.get("input")
        if isinstance(args, Mapping) and name == "read" and isinstance(args.get("path"), str):
            details.append("path=" + json.dumps(args["path"], ensure_ascii=False))
        changes = meta.get("file_changes")
        if isinstance(changes, tuple):
            # A read says nothing about who created the file. Only exact
            # before/after images with explicit absence support provenance.
            paths: dict[str, str] = {}
            for change in changes:
                if not isinstance(change, Mapping) or not isinstance(path := change.get("path"), str):
                    continue
                paths[path] = "paths"
                if meta.get("coverage") != "exact" or not {"before", "after"} <= change.keys():
                    continue
                for _, before, after in file_changes({"file_changes": (change,)}):
                    if after and not before:
                        paths[path] = "created"
                    elif before and not after:
                        paths[path] = "deleted"
                    elif before and after and before != after:
                        paths[path] = "modified"
            for label in dict.fromkeys(paths.values()):
                names = [path for path, kind in paths.items() if kind == label]
                details.append(label + "=" + json.dumps(names, ensure_ascii=False))
        if details or seq in priority:
            status = json.dumps(payload.get("status"))
            note = f"{json.dumps(name)} status={status} " + " ".join(details)
            notes[seq] = note if len(note) <= _RECEIPT_CHARS else note[:_RECEIPT_CHARS - 1] + "…"
    # Reserve one slot per high-value category, then recent evidence and
    # recent navigation. Carry the category, never parse model prose for it.
    latest = {priority[n]: n for n in sorted(priority)}
    keep = set(latest.values())
    for seq in (*sorted(priority, reverse=True), *sorted(notes, reverse=True)):
        if len(keep) >= _RECEIPT_LIMIT:
            break
        keep.add(seq)
    return ({str(n): notes[n] for n in sorted(keep)},
            {str(n): priority[n] for n in sorted(keep) if n in priority})


def _contains_argument(value: JsonValue, query: str) -> bool:
    if isinstance(value, Mapping):
        return any(_contains_argument(field, query) for field in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_argument(field, query) for field in value)
    return value == query


def find_compacted_evidence(
    store: Store, artifacts: ArtifactStore, thread_id: str, turn_id: str, query: str, *, include_live: bool = False,
) -> tuple[str | None, int | None, bytes] | None:
    """Resolve a receipt in its original Turn. Index pages are not artifacts."""
    matches: dict[int, tuple[str, int, bytes]] = {}
    before = None
    cursor, _, rest = query.partition(" ")
    if cursor.startswith("before:") and rest and cursor[7:].isdecimal() and len(cursor) <= 26:
        before = int(cursor[7:])
        query = rest
    literal = query.startswith("arg:")
    if query in ("history:", "task.md") or query.startswith("event:"):
        page_data = journal_page(store, thread_id, turn_id, query, before)
        return (None, None, page_data) if page_data else None
    exact = query.startswith("seq:") and query[4:].isdecimal()
    source_seq = int(query[4:]) if exact and len(query) <= 23 else None
    if query == "receipts:":
        # Include live receipts as well. Use the canonical effective pairing,
        # never a model-supplied ID, stale receipt or previous evidence read.
        history = call_history(
            [
                i
                for i in store.read_turn_items(turn_id)
                if i.thread_id == thread_id and i.kind != ItemKind.PROGRAM_REQUEST
            ]
        )
        page = sorted(((seq, history.declarations[key].name) for key, (seq, _) in history.results.items()
                       if history.declarations[key].name != "read_artifact" and (before is None or seq < before)),
                      reverse=True)
        lines = [f"seq:{seq} {name}" for seq, name in page[:32]]
        if len(page) > 32:
            lines.append(f"Older receipts: find='before:{page[31][0]} receipts:'")
        return None, None, "\n".join(lines or ["No receipts in this Turn."]).encode()
    argument = query[4:] if literal else query
    summaries = store.snapshot(lambda conn: receipt_archives_tx(conn, thread_id, source_seq))
    for summary in summaries:
        pointer = summary.payload.get("evidence_artifact")
        if not isinstance(pointer, str) or not pointer.startswith("artifact://"):
            continue
        digest = pointer.removeprefix("artifact://")
        try:
            archive = artifacts.get(digest)
        except ArtifactIntegrityError:
            archive = _recover_archive(store, summary, digest)
            if archive is None:
                raise
        if archive is None:
            archive = _recover_archive(store, summary, digest)
            if archive is None:
                refs = summary.payload.get("receipt_seqs")
                if exact and isinstance(refs, tuple) and source_seq in refs:
                    raise ArtifactIntegrityError("archived receipt unavailable and journal recovery failed")
                continue
        for line in archive.splitlines():
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if (
                not isinstance(record, dict) or record.get("thread_id", thread_id) != thread_id
                or record.get("turn_id", summary.turn_id) != turn_id or record.get("effective") is False
            ):
                continue
            if record.get("kind") != ItemKind.TOOL_RESULT or not isinstance(call := record.get("call"), dict):
                continue
            # An archive read can repeat the query in its own arguments. It is
            # a reference to the original receipt, so skip it during lookup.
            if call.get("name") == "read_artifact":
                continue
            if type(seq := record.get("seq")) is not int:
                continue
            if before is not None and seq >= before:
                continue
            selected = query == f"seq:{seq}" if exact else _contains_argument(call.get("input"), argument)
            if selected:
                matches.setdefault(seq, (digest, seq, line))
    if include_live and not matches and source_seq is not None and 0 < source_seq < 2**63:
        # A still-live result can also have an elision marker. No archive
        # exists yet. Serve just the effective receipt from the same Turn.
        live = store.snapshot(
            lambda conn: read_thread_items_tx(
                conn,
                thread_id,
                turn_id=turn_id,
                kinds=(
                    ItemKind.MODEL_RESPONSE,
                    ItemKind.OPERATOR_REQUEST,
                    ItemKind.TOOL_DISPATCH,
                    ItemKind.TOOL_RESULT,
                ),
            )
        )
        for record in _evidence_records(live):
            call = record.get("call")
            if (record.get("seq") == source_seq and record.get("effective") is True
                    and isinstance(call, Mapping) and call.get("name") != "read_artifact"):
                return None, source_seq, _archive_bytes([record])
    if len(matches) > 1:
        batch = sorted(matches, reverse=True)[:32]
        candidates = ", ".join(f"seq:{seq}" for seq in reversed(batch))
        next_batch = f"; older matches: find='before:{batch[-1]} {query}'" if len(matches) > len(batch) else ""
        raise ValueError(f"multiple receipts in this Turn, repeat find with seq:N: {candidates}{next_batch}")
    return next(iter(matches.values()), None)


# ---------------------------------------------------------------------------
# 覆盖区间选择
# ---------------------------------------------------------------------------


def _recent_users(
    visible: list[Item], limit: int, cost: Callable[[str], int],
    attachment_content: Callable[[AttachmentRef], str] | None,
) -> list[Item]:
    """Reserve recent user originals by identity, newest first (Codex compact.rs)."""
    allowance = limit // 5
    protected = set()
    for item in reversed(visible):
        if item.kind != ItemKind.USER_MESSAGE:
            continue
        projection = to_messages([item], attachment_content=attachment_content)
        if not projection:
            continue
        allowance -= cost(projection[0].content)
        if allowance < 0:
            break
        protected.add(item.seq)
    return [i for i in visible if i.seq not in protected]


def _automatic_coverage(
    visible: list[Item], active: Sequence[Item], measure: Callable[[list[Item]], int],
    fits: Callable[[str], bool], attachment_content: Callable[[AttachmentRef], str] | None,
    before: int, limit: int, reserve: int, urgent: bool, rejected: frozenset[int],
) -> tuple[int, int, list[Item], str] | None:
    """Choose closed rounds by wire cost, then bound the separate summary input.

    Keep the newest round when possible. A hard overflow may consume it.
    Full history and all protected inputs stay live until atomic replacement.
    """
    ordered = sorted(
        _without_interleaved_windows([i for i in visible if i.kind not in _NON_COVERABLE_KINDS]),
        key=lambda item: event_span(item)[1],
    )
    best = None
    best_gain = 0
    for segment in _closed_segments(ordered, len(ordered) - 1):
        if not segment:
            continue
        last = len(segment) - 1

        def prefix(index: int, groups: list[tuple[int, int]] = segment) -> list[Item]:
            return ordered[groups[0][0]:groups[index][1] + 1]

        def remaining(index: int) -> int:
            removed = {i.seq for i in prefix(index)}
            return measure([i for i in active if i.seq not in removed])

        def render(index: int) -> str:
            return _summary_prompt(prefix(index), attachment_content=attachment_content)

        # Binary search the smallest prefix that pays for the handoff and
        # breathing room. Do not equate truncated summary text with wire cost.
        low, high = 0, last
        target = limit - max(reserve, limit // 6) - reserve // 2
        while low < high:
            mid = (low + high) // 2
            if remaining(mid) <= target:
                high = mid
            else:
                low = mid + 1
        wanted = low
        # Preserve the results the model just requested. Dropping them
        # before their first sampling tends to cause the very same reads.
        # Only an individually oversized round or hard pressure may evict it.
        if not urgent and wanted == last and segment[last][1] == len(ordered) - 1:
            with_latest = remaining(last - 1) if last else before
            if with_latest - remaining(last) <= limit:
                if not last:
                    continue
                wanted -= 1
        # Like Claude's preserved segment, keep a working set of recent
        # complete rounds across successive replacements. A tiny soft
        # window must not keep evicting the files the model is using.
        if (not urgent and segment[last][1] == len(ordered) - 1
                and any(i.kind == ItemKind.SUMMARY for i in active)):
            tail_start = last
            while tail_start > 0 and last - tail_start < 2:
                lo, hi = segment[tail_start - 1]
                if not any(i.kind == ItemKind.TOOL_RESULT for i in ordered[lo:hi+1]):
                    break
                cost = remaining(tail_start - 2) if tail_start > 1 else before
                if cost - remaining(last) > limit:
                    break
                tail_start -= 1
            if tail_start == 0:
                continue
            wanted = min(wanted, tail_start - 1)
        low, high = 0, wanted
        while low < high:
            mid = (low + high + 1) // 2
            if fits(render(mid)):
                low = mid
            else:
                high = mid - 1
        index = low
        # A tiny prefix must not hide a large following group. A prior
        # summary may be merged with other summaries even with no new rows.
        while index < wanted and (
            all(i.kind == ItemKind.SUMMARY for i in prefix(index))
            or before - remaining(index) < max(64, reserve)
        ):
            index += 1
            if not fits(render(index)):
                break
        if rejected:
            # Never pay for the identical failed prefix twice on hard rescue.
            if {i.seq for i in prefix(index)} <= rejected:
                if index == last:
                    continue
                index += 1
        selected = prefix(index)
        if len(selected) == 1 and selected[0].kind == ItemKind.SUMMARY:
            continue
        gain = before - remaining(index)
        if gain <= max(best_gain, reserve):
            continue
        if reserve and gain < reserve + min(reserve // 2, max(0, before - limit)):
            continue
        spans = [event_span(i) for i in selected]
        best = min(a for a, _ in spans), max(b for _, b in spans), selected, render(index)
        best_gain = gain
    return best


def _fitting_coverage(
    visible: Sequence[Item], keep_tail_items: int, fits: Callable[[str], bool],
    attachment_content: Callable[[AttachmentRef], str] | None,
) -> tuple[int, int, list[Item], str] | None:
    """Fit a contiguous range of complete windows, leaving indivisible gaps live."""
    # Keep the cutoff in ledger order. A summary may be appended *after* the
    # live tail, but replaces earlier work and belongs with that work.
    ledger = _without_interleaved_windows(sorted(visible, key=lambda item: item.seq))
    candidates = [item.seq for item in ledger if item.kind not in _NON_COVERABLE_KINDS]
    if len(candidates) <= max(0, keep_tail_items):
        return None
    cutoff = candidates[-max(0, keep_tail_items) - 1]
    ordered = sorted(ledger, key=lambda item: event_span(item)[1])
    upper = sum(event_span(item)[1] <= cutoff for item in ordered) - 1
    for segment in _closed_segments(ordered, upper):
        for first, (start, _) in enumerate(segment):
            best = None
            low, high = first, len(segment) - 1
            while low <= high:
                middle = (low + high) // 2
                end = segment[middle][1]
                selected = ordered[start:end + 1]
                prompt = _summary_prompt(selected, attachment_content=attachment_content)
                if fits(prompt):
                    if any(
                        item.kind not in _NON_COVERABLE_KINDS and item.kind != ItemKind.SUMMARY
                        for item in selected
                    ):
                        best = selected, prompt
                    low = middle + 1
                else:
                    high = middle - 1
            if best is not None:
                selected, prompt = best
                # Keep the logical history range separate from the exact set of
                # ledger rows replaced by the checkpoint (covered_seqs).
                spans = [event_span(item) for item in selected if item.kind not in _NON_COVERABLE_KINDS]
                return min(start for start, _ in spans), max(end for _, end in spans), selected, prompt
    return None


def _without_interleaved_windows(ordered: list[Item]) -> list[Item]:
    """Hold a suspended Turn's declarations and receipts, not the intervening Turns."""
    history = call_history(ordered)
    paired = history.results
    run = 0
    turn_runs: list[int] = []
    for position, item in enumerate(ordered):
        if position and item.turn_id != ordered[position - 1].turn_id:
            run += 1
        turn_runs.append(run)
    declarations: set[int] = set()
    held: set[DeclarationKey] = set()
    for position, item in enumerate(ordered):
        if item.kind not in (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST):
            continue
        call_ids = _declaration_call_ids(item) or []
        if any(
            (ref := paired.get((item.turn_id, item.seq, call_id))) is not None
            and turn_runs[ref[1]] != turn_runs[position] for call_id in call_ids
        ):
            declarations.add(item.seq)
            held.update((item.turn_id, item.seq, call_id) for call_id in call_ids)
    return [
        item for item in ordered if item.seq not in declarations
        and (item.seq not in history.owners or history.owners[item.seq] not in held)
    ]


def _closed_segments(ordered: Sequence[Item], upper: int) -> list[list[tuple[int, int]]]:
    """Partition overlapping declarations and receipts into indivisible units."""
    paired = pair_tool_results(ordered)
    segments: list[list[tuple[int, int]]] = [[]]
    start = 0
    while start <= upper:
        end = index = start
        blocked = False
        while index <= end and end <= upper:
            item = ordered[index]
            if item.kind in (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST):
                call_ids = _declaration_call_ids(item)
                if call_ids is None:
                    blocked = True
                for call_id in call_ids or ():
                    ref = paired.get((item.turn_id, item.seq, call_id))
                    if ref is None:
                        blocked = True
                        continue
                    end = max(end, ref[1])
                    blocked |= ordered[ref[1]].payload.get("status") == "outcome_unknown"
            index += 1
        if end > upper:
            break
        if blocked:
            if segments[-1]:
                segments.append([])
        else:
            segments[-1].append((start, end))
        start = end + 1
    return segments


def _declaration_call_ids(item: Item) -> list[str] | None:
    """枚举一条 ``model_response`` 声明的 call_id;``None`` 表示畸形/不可判定。

    只看 call_id 本身(配对判据仍在 ``pair_tool_results``);缺 ``name`` 等更深
    结构由 pair_tool_results 的严格重建决定,保守起见这里也把畸形当屏障。
    """
    raw_calls = item.payload.get("tool_calls")
    if raw_calls is None:
        return []
    if not isinstance(raw_calls, (list, tuple)):
        return None
    call_ids: list[str] = []
    for entry in raw_calls:
        if not isinstance(entry, Mapping):
            return None
        call_id = entry.get("call_id")
        if not isinstance(call_id, str):
            return None
        call_ids.append(call_id)
    return call_ids


def _summary_prompt(
    covered_items: Sequence[Item],
    *, attachment_content: Callable[[AttachmentRef], str] | None = None,
) -> str:
    """Measure only the incremental input, not the prior handoff."""
    return _render_groups(_summary_groups(covered_items, attachment_content=attachment_content))


def _summary_groups(
    items: Sequence[Item], *, attachment_content: Callable[[AttachmentRef], str] | None,
    turn_id: str | None = None,
) -> _Groups:
    """Use the same effective pairing as sampling, including reused IDs."""
    visible = elide_old_tool_outputs(items, keep_last=0)
    history = call_history(visible)
    groups: list[tuple[_Source, ...]] = []
    for item in visible:
        if item.kind in (ItemKind.SUMMARY, ItemKind.STEERING, ItemKind.TOOL_DISPATCH):
            continue
        if item.kind not in (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST, ItemKind.USER_MESSAGE,
                             ItemKind.COMPLETION_FEEDBACK):
            continue
        calls = declared_tool_calls(item) or ()
        projected = to_messages([item], attachment_content=attachment_content)
        if not projected:
            continue
        message = projected[0]
        if not calls:
            groups.append((_Source(f"[event:{item.seq}] {message.role}: ", message.content),))
            continue
        group = []
        if message.content:
            group.append(_Source("assistant: ", message.content))
        for call in calls:
            key = item.turn_id, item.seq, call.call_id
            plan = call.name == "update_plan"
            args = "[plan stored separately]" if plan else _bounded_arguments(call.input)
            dispatch = f"[dispatch] {call.name}[{call.call_id}]({args})\n"
            if not (ref := history.results.get(key)):
                group.append(_Source("", dispatch))
                continue
            result = visible[ref[1]]
            in_scope = (turn_id is None or item.turn_id == turn_id) and call.name != "read_artifact"
            receipt = result.seq if in_scope else None
            body = render_tool_observation(result.payload, tool_result_text(result.payload))
            if journal_result(result, call.name, call.input):
                body = "[Turn-local journal page omitted]"
            elif plan:
                body = f"status={result.payload.get('status')} [plan stored separately]"
            label = f"seq:{result.seq}" if receipt else f"seq:{result.seq} not citable"
            group.append(_Source(f"[result {label}] tool[{call.call_id}]: ", body, receipt, dispatch))
        groups.append(tuple(group))
    return tuple(groups)


def _bounded_arguments(arguments: Mapping[str, JsonValue]) -> str:
    """Bound each value so a bulk payload cannot hide other arguments."""
    fields = []
    for name, value in sorted(arguments.items()):
        rendered = json.dumps(thaw_json(value), ensure_ascii=False, sort_keys=True)
        if len(rendered) > _ARGS_PREVIEW_CHARS:
            rendered = json.dumps(rendered[:_ARGS_PREVIEW_CHARS] + " [argument preview]", ensure_ascii=False)
        fields.append(f"{json.dumps(name, ensure_ascii=False)}: {rendered}")
    return "{" + ", ".join(fields) + "}"
