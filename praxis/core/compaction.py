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

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from sqlite3 import Connection
from typing import Final

from praxis.core.budget import BudgetTracker
from praxis.core.context import (
    CONTEXT_CHECKPOINT_VERSION,
    build_context,
    declared_tool_calls,
    elide_old_tool_outputs,
    pair_tool_results,
    to_messages,
)
from praxis.protocol.attachments import AttachmentRef
from praxis.protocol.channels import ChannelForbiddenError
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, thaw_json
from praxis.protocol.models import (
    ModelAdapter,
    ModelMessage,
    ModelSettings,
    ModelSpec,
    Usage,
    WireRequest,
    usage_payload,
)
from praxis.protocol.retry import ModelDispatchRefusedError
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry, Store, read_thread_items_tx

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
_DEFAULT_MODEL_SETTINGS = ModelSettings()

# 这些 kind 不参与覆盖区间选择(turn_status/approval_* 不投影成模型消息;
# 排除它们能让"最后 keep_tail_items 条"数的是真正的对话内容)。
_NON_COVERABLE_KINDS: Final = frozenset(
    {
        ItemKind.TURN_STATUS, ItemKind.APPROVAL_REQUEST, ItemKind.APPROVAL_DECISION,
        ItemKind.APPROVAL_REVIEW, ItemKind.APPROVAL_CONSUMED,
        ItemKind.MODEL_BUDGET_CLAIM, ItemKind.MODEL_BUDGET_DISPATCH, ItemKind.MODEL_BUDGET_SETTLED,
        ItemKind.COMPACTION_BOUNDARY,
    }
)

_SUMMARY_INSTRUCTION: Final = (
    "请把下面的对话压缩成简洁的中文摘要:保留事实、决定、未完成事项和关键结果;"
    "按相同 ID 配对工具调用和结果,引用实际传入的路径;区分已经执行的步骤和计划。"
    "只输出摘要正文,不要编造,不要复述无关细节。"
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


def default_summary_prompt_max_chars(spec: ModelSpec) -> int:
    """摘要请求正文上限 = ``min(安全上界, context_window_tokens // 4)``。

    K-4:16k 字符的常量硬顶在小窗口本地模型(本阶段目标场景)上远超 4096
    token 窗口,摘要请求会被 provider 拒收 → 静默不压缩(Task 9 I-1 复发)。
    按窗口的四分之一推导,仍受 ``SUMMARY_PROMPT_MAX_CHARS`` 安全上界约束;
    最小保证 1 字符(不产生空 prompt 的第二个诡异路径)。
    """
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
) -> CompactionOutcome | None:
    """超阈值时压缩 ``items`` 的较旧部分;未超阈值/失败 → ``None``。

    1. 按 D11 读侧链 ``build_context`` → ``elide_old_tool_outputs`` → ``to_messages``
       构建与 turn 真实请求一致的投影,经 ``adapter.build_request`` 定型的字节测量;
       ``<= limit_tokens`` 直接返回 ``None``(不写任何东西);
    2. 覆盖区间 = 可见对话中除最后 ``keep_tail_items`` 条可压缩 item 之外的部分;
       上界按 R-T9-2 回退到不切断声明窗口的位置;为空 → ``compacted=False`` 的
       ``CompactionOutcome``(K-1:区分"无覆盖区间"与失败;turn 据此避免空转);
    3. 用**同一个** ``adapter.complete()`` 请求摘要(单次调用,不再递归压缩);
       摘要投影同样经过 elide,并有 ``summary_prompt_max_chars`` 硬上限
       (K-4:composition 按 ModelSpec 上下文窗口注入);
    4. 一次批量追加 ``SUMMARY`` + ``COMPACTION_BOUNDARY`` 两条 item,摘要 usage
       随摘要 item 落库(H-1);
    5. 任何失败 → ``logger.warning`` + ``None``。

    ``measure_tokens`` 是 D2 的唯一测量入口(``measure_request``)的注入形式:
    ``praxis_core_purity`` 禁止 core import adapters,由 composition 注入。
    ``request``/``measured_tokens``(K-1):turn 已按**真实出站请求**(含 system
    与 tools)算出的测量结果直接传入,压缩判定与 turn 共用同一次口径;仅当
    两者都未给出时才在本函数内重建投影请求(直连测试路径)。
    """
    if measure_tokens is None:
        logger.warning("compaction skipped: no token measurement injected")
        return None
    claim_id: str | None = None
    try:
        # Current user input and Turn-scoped steering are preserved verbatim.
        visible = [item for item in build_context(items, active_turn_id=turn_id)
                   if item.turn_id != turn_id or item.kind not in (ItemKind.USER_MESSAGE, ItemKind.STEERING)]
        if request is None or measured_tokens is None:
            active_context = build_context(items, active_turn_id=turn_id)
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

        coverage = _fitting_coverage(visible, keep_tail_items, fits, attachment_content)
        if coverage is None:
            # K-1:超限但没有任何可覆盖区间。不是失败,也不写 item;调用方
            # 仍需把本轮标记为"已尝试"以免同一 turn 无限重试。
            logger.info("compaction skipped: no coverable range")
            return CompactionOutcome(compacted=False)
        covered_from, covered_to, covered_items, prompt = coverage

        summary_req = summary_request(prompt)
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
            raise
        summary_text = response.content.strip()
        if not summary_text:
            if budget is not None:
                budget.settle_model(claim_id, response.usage, [])
            logger.warning("compaction produced an empty summary; leaving context unchanged")
            return None

        # Capture the exact replacement at the watermark used by the request.
        # Concurrent steering and tool receipts will be replayed after it.
        covered = {item.seq for item in covered_items}
        raw = build_context(source_window if source_window is not None else items, active_turn_id=turn_id)
        through = source_through_seq if source_through_seq is not None else max(item.seq for item in items)
        retained = sorted({
            item.seq for item in raw if item.seq not in covered and item.kind != ItemKind.COMPACTION_BOUNDARY
        })
        evidence: dict[str, JsonValue] = {}
        if artifacts is not None:
            sources = _evidence_records(covered_items)
            if sources:
                try:
                    body = "\n".join(json.dumps(thaw_json(source), ensure_ascii=False) for source in sources)
                    evidence["evidence_artifact"] = f"artifact://{artifacts.put(body.encode('utf-8'))}"
                except OSError:
                    if budget is not None:
                        budget.settle_model(claim_id, response.usage, [])
                    logger.warning("could not store compacted tool evidence; retaining original context", exc_info=True)
                    return None
        entries = [
                ItemEntry(
                    kind=ItemKind.SUMMARY,
                    payload={
                        "text": summary_text,
                        "covered_from": covered_from,
                        "covered_to": covered_to,
                        "source_through_seq": through,
                        "compact_version": COMPACT_VERSION,
                        "model_id": summary_req.model,
                        # H-1:摘要调用的 usage 不再丢弃。
                        "usage": usage_payload(response.usage),
                        **evidence,
                    },
                ),
                ItemEntry(
                    kind=ItemKind.COMPACTION_BOUNDARY,
                    payload={
                        "algorithm_version": CONTEXT_CHECKPOINT_VERSION,
                        "covered_from": covered_from,
                        "covered_to": covered_to,
                        "source_through_seq": through,
                        "retained_seqs": tuple(retained),
                        "covered_seqs": tuple(sorted(covered)),
                    },
                ),
        ]
        if budget is not None:
            budget.settle_model(claim_id, response.usage, entries)
        else:
            store.append_items(thread_id, turn_id, entries)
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


def _evidence_records(items: Sequence[Item]) -> list[dict[str, JsonValue]]:
    declarations: dict[tuple[int, str], dict[str, JsonValue]] = {
        (item.seq, call.call_id): {"name": call.name, "arguments": call.arguments}
        for item in items
        for call in declared_tool_calls(item) or ()
    }
    records: list[dict[str, JsonValue]] = []
    for item in items:
        if not (item.kind == ItemKind.TOOL_RESULT
                or item.kind == ItemKind.SUMMARY and "evidence_artifact" in item.payload):
            continue
        record: dict[str, JsonValue] = {
            "seq": item.seq, "kind": item.kind, "payload": item.payload,
        }
        window, call_id = item.payload.get("window_seq"), item.payload.get("call_id")
        if type(window) is int and isinstance(call_id, str):
            if call := declarations.get((window, call_id)):
                record["call"] = call
        records.append(record)
    return records


def _contains_argument(value: JsonValue, query: str) -> bool:
    if isinstance(value, Mapping):
        return any(_contains_argument(field, query) for field in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_argument(field, query) for field in value)
    return value == query


def find_compacted_evidence(
    store: Store, artifacts: ArtifactStore, thread_id: str, turn_id: str, query: str,
) -> tuple[str, int, bytes] | None:
    """Find the original receipt by its declaration in the current Turn's archives."""
    summaries = store.snapshot(lambda conn: read_thread_items_tx(
        conn, thread_id, turn_id=turn_id, kinds=(ItemKind.SUMMARY,), newest_first=True,
    ))
    for summary in summaries:
        pointer = summary.payload.get("evidence_artifact")
        if not isinstance(pointer, str) or not pointer.startswith("artifact://"):
            continue
        digest = pointer.removeprefix("artifact://")
        archive = artifacts.get(digest)
        if archive is None:
            continue
        for line in archive.splitlines():
            record = json.loads(line)
            if record.get("kind") != ItemKind.TOOL_RESULT or not isinstance(call := record.get("call"), dict):
                continue
            # An archive read can repeat the query in its own arguments. It is
            # a reference to the original receipt, so skip it during lookup.
            if call.get("name") == "read_artifact":
                continue
            if (
                _contains_argument(call.get("arguments"), query)
                and type(seq := record.get("seq")) is int
            ):
                return digest, seq, line
    return None


# ---------------------------------------------------------------------------
# 覆盖区间选择
# ---------------------------------------------------------------------------


def _fitting_coverage(
    visible: Sequence[Item], keep_tail_items: int, fits: Callable[[str], bool],
    attachment_content: Callable[[AttachmentRef], str] | None,
) -> tuple[int, int, list[Item], str] | None:
    """Fit a contiguous range of complete windows, leaving indivisible gaps live."""
    ordered = _without_interleaved_windows(sorted(visible, key=lambda item: item.seq))
    candidates = [index for index, item in enumerate(ordered) if item.kind not in _NON_COVERABLE_KINDS]
    if len(candidates) <= keep_tail_items:
        return None
    upper = candidates[len(candidates) - max(0, keep_tail_items) - 1]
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
                        best = selected[0].seq, selected[-1].seq, selected, prompt
                    low = middle + 1
                else:
                    high = middle - 1
            if best is not None:
                return best
    return None


def _without_interleaved_windows(ordered: list[Item]) -> list[Item]:
    """Hold a suspended Turn's declarations and receipts, not the intervening Turns."""
    paired, _ = pair_tool_results(ordered)
    run = 0
    turn_runs: list[int] = []
    for position, item in enumerate(ordered):
        if position and item.turn_id != ordered[position - 1].turn_id:
            run += 1
        turn_runs.append(run)
    declarations: set[int] = set()
    receipts: set[tuple[str | None, str]] = set()
    for position, item in enumerate(ordered):
        if item.kind not in (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST):
            continue
        call_ids = _declaration_call_ids(item) or []
        if any(
            (ref := paired.get((item.turn_id, item.seq, call_id))) is not None
            and turn_runs[ref[1]] != turn_runs[position] for call_id in call_ids
        ):
            declarations.add(item.seq)
            receipts.update((item.turn_id, call_id) for call_id in call_ids)
    return [item for item in ordered if item.seq not in declarations and not (
        item.kind == ItemKind.TOOL_RESULT and isinstance(call_id := item.payload.get("call_id"), str)
        and (item.turn_id, call_id) in receipts
    )]


def _closed_segments(ordered: Sequence[Item], upper: int) -> list[list[tuple[int, int]]]:
    """Partition overlapping declarations and receipts into indivisible units."""
    paired, _ = pair_tool_results(ordered)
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
    """Render candidate coverage without truncating its message projection."""
    projection = "\n".join(
        _render_message(message)
        for message in to_messages(
            elide_old_tool_outputs(covered_items, keep_last=0), attachment_content=attachment_content,
        )
    )
    return f"{_SUMMARY_INSTRUCTION}\n\n{projection}"


def _render_message(message: ModelMessage) -> str:
    """Keep the original association between a tool target and its result."""
    parts: list[str] = []
    if message.content:
        parts.append(message.content)
    if message.tool_calls:
        rendered_calls = ", ".join(
            f"{call.name}[{call.call_id}]({_bounded_arguments(call.arguments)})" for call in message.tool_calls
        )
        parts.append(f"[tool_calls: {rendered_calls}]")
    role = f"tool[{message.tool_call_id}]" if message.role == "tool" else message.role
    return f"{role}: {' '.join(parts)}"


def _bounded_arguments(arguments: Mapping[str, JsonValue]) -> str:
    """Bound each value so a bulk payload cannot hide other arguments."""
    fields = []
    for name, value in sorted(arguments.items()):
        rendered = json.dumps(thaw_json(value), ensure_ascii=False, sort_keys=True)
        if len(rendered) > _ARGS_PREVIEW_CHARS:
            rendered = json.dumps(rendered[:_ARGS_PREVIEW_CHARS] + " [argument preview]", ensure_ascii=False)
        fields.append(f"{json.dumps(name, ensure_ascii=False)}: {rendered}")
    return "{" + ", ".join(fields) + "}"
