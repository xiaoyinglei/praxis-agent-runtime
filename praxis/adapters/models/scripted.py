"""脚本驱动适配器:按预置剧本依次返回 ModelResponse。

测试与验收的确定性引擎,不触网;``delay_seconds`` 提供 kill -9 窗口
控制(恢复路径测试用)。剧本耗尽即抛 ScriptExhausted——绝不静默循环。

``stream()`` 把剧本切成真实的事件序列,``complete()`` 与生产适配器一样
走 ``assemble_model_events(await collect_events(...))``:验收测试因此驱动的
是**同一条**装配路径,而不是脚本专属的旁路。

``build_request`` 也用 ``openai_payload`` 定型确定性 ``serialized_json``:
scripted 路径的 token 测量不是空转,压缩阈值测试才能真的被驱动(R-T2-3)。
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from praxis.adapters.models.base import openai_payload, wire_json
from praxis.protocol.json import thaw_json
from praxis.protocol.models import (
    ModelEvent,
    ModelMessage,
    ModelReasoningDelta,
    ModelResponse,
    ModelSettings,
    ModelStreamFinished,
    ModelTextDelta,
    ModelToolCall,
    ModelToolCallDelta,
    Usage,
    WireRequest,
    assemble_model_events,
    collect_events,
)
from praxis.protocol.retry import ModelRequestStaleError
from praxis.protocol.tools import ToolDefinition

_SCRIPTED_MODEL_ID = "scripted"
_SCRIPTED_MAX_OUTPUT_TOKENS = 4096
_SCRIPTED_WIRE_REVISION = "praxis-scripted-wire-v1"


class ScriptExhausted(RuntimeError):  # noqa: N818 — 名称由 Task 9 brief 契约固定
    """剧本已用完而 turn 循环仍在请求补全。"""


class ScriptedAdapter:
    """满足 ModelAdapter 协议的固定剧本实现。"""

    def __init__(self, responses: Sequence[ModelResponse], *, delay_seconds: float = 0.0) -> None:
        self._responses = tuple(responses)
        self._delay_seconds = delay_seconds
        self._script_id = uuid4().hex
        self._next_index = 0
        self._frame_lock = threading.Lock()
        self.last_request: WireRequest | None = None

    def build_request(
        self,
        messages: Sequence[ModelMessage],
        tools: Sequence[ToolDefinition],
        settings: ModelSettings,
    ) -> WireRequest:
        """构建并记录最近一次请求,供测试断言循环传给适配器的内容。"""
        with self._frame_lock:
            index = self._next_index
            usage = self._responses[index].usage if index < len(self._responses) else Usage(0, 0)
        request = WireRequest(
            model=_SCRIPTED_MODEL_ID,
            messages=tuple(messages),
            tools=tuple(tools),
            max_output_tokens=(
                settings.max_output_tokens
                if settings.max_output_tokens is not None
                else _SCRIPTED_MAX_OUTPUT_TOKENS
            ),
            provider_options={},
            temperature=settings.temperature,
            wire_revision=_SCRIPTED_WIRE_REVISION,
            local_usage=usage,
            local_frame=(self._script_id, index),
        )
        prepared = replace(
            request, serialized_json=wire_json(openai_payload(request, stream=True))
        )
        self.last_request = prepared
        return prepared

    async def stream(self, req: WireRequest) -> AsyncIterator[ModelEvent]:
        """消费下一条剧本,按内容/工具调用/finish 切成事件帧。"""
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        with self._frame_lock:
            index = self._next_index
            if req.local_frame != (self._script_id, index):
                raise ModelRequestStaleError("the prepared script frame is no longer current")
            if index >= len(self._responses):
                raise ScriptExhausted(
                    f"script exhausted after {len(self._responses)} response(s); "
                    f"request model={req.model!r}"
                )
            response = self._responses[index]
            self._next_index += 1
        if response.reasoning:
            yield ModelReasoningDelta(response.reasoning)
        if response.content:
            yield ModelTextDelta(response.content)
        for index, call in enumerate(response.tool_calls):
            yield ModelToolCallDelta(
                index=index,
                call_id=call.call_id,
                name_fragment=call.name,
                arguments_fragment=json.dumps(thaw_json(call.arguments), ensure_ascii=False),
            )
        yield ModelStreamFinished(response.usage, response.finish_reason)

    async def complete(self, req: WireRequest) -> ModelResponse:
        return assemble_model_events(await collect_events(self.stream(req)))


def _scripted_usage(index: int, raw_usage: object) -> Usage:
    if not isinstance(raw_usage, Mapping):
        raise ValueError(f"scripted entry [{index}] usage must be an object")
    input_tokens = raw_usage.get("input_tokens", 0)
    output_tokens = raw_usage.get("output_tokens", 0)
    cached_tokens = raw_usage.get("cached_input_tokens", 0)
    if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens, cached_tokens)):
        raise ValueError(f"scripted entry [{index}] usage token counts must be non-negative integers")
    if cached_tokens > input_tokens:
        raise ValueError(f"scripted entry [{index}] cache hits cannot exceed input tokens")
    return Usage(input_tokens, output_tokens, cached_input_tokens=cached_tokens)


def scripted_response_from_entry(index: int, entry: object) -> ModelResponse:
    """一条剧本 JSON 记录 → ModelResponse;畸形输入 → BadParameter(退出码 3)。"""
    if not isinstance(entry, Mapping):
        raise ValueError(f"scripted entry [{index}] must be an object, got {type(entry).__name__}")
    content = entry.get("content")
    if not isinstance(content, str):
        raise ValueError(f"scripted entry [{index}] needs a string 'content' field")
    calls: list[ModelToolCall] = []
    raw_calls = entry.get("tool_calls") or []
    if not isinstance(raw_calls, (list, tuple)):
        raise ValueError(f"scripted entry [{index}] 'tool_calls' must be a list")
    for call_index, call in enumerate(raw_calls):
        if not isinstance(call, Mapping):
            raise ValueError(f"scripted entry [{index}] tool_calls[{call_index}] must be an object")
        call_id, name = call.get("call_id"), call.get("name")
        arguments = call.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(call_id, str) or not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError(
                f"scripted entry [{index}] tool_calls[{call_index}] needs string call_id/name + object arguments"
            )
        calls.append(ModelToolCall(call_id=call_id, name=name, arguments=arguments))
    finish_reason = entry.get("finish_reason")
    if not isinstance(finish_reason, str) or not finish_reason:
        finish_reason = "tool_calls" if calls else "stop"
    reasoning = entry.get("reasoning", "")
    if not isinstance(reasoning, str):
        raise ValueError(f"scripted entry [{index}] 'reasoning' must be a string")
    return ModelResponse(
        content=content,
        tool_calls=tuple(calls),
        usage=_scripted_usage(index, entry["usage"]) if "usage" in entry else Usage(0, 0),
        finish_reason=finish_reason,
        reasoning=reasoning,
    )


def load_scripted_responses(path: Path) -> list[ModelResponse]:
    """剧本格式:``[{content, tool_calls?: [{call_id, name, arguments?}], reasoning?, finish_reason?}]``。

    ``reasoning`` 可选(缺省空串),用于端到端驱动思考通道(R-T2-6)。
    ``usage`` 可选，提供非负整数 ``input_tokens`` 和 ``output_tokens``，缺省为零。
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"--scripted file not found: {path}") from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read scripted JSON {path}: {exc}") from None
    if not isinstance(raw, list):
        raise ValueError("scripted JSON must be a list of response objects")
    return [scripted_response_from_entry(index, entry) for index, entry in enumerate(raw)]
