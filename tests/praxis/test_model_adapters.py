"""adapters.models:唯一 build_request 合并、OpenAI 兼容非流式解析、脚本驱动(设计 §5.9 最小面)。

全部离线:真实 provider 调用用 httpx.MockTransport 替身,不触网。
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest

from praxis.adapters.models.base import collect_events, to_openai_messages, to_openai_tools
from praxis.adapters.models.ollama import OllamaAdapter
from praxis.adapters.models.openai_compat import OpenAICompatAdapter
from praxis.adapters.models.scripted import ScriptedAdapter, ScriptExhausted
from praxis.adapters.models.tokenization import measure_request
from praxis.protocol.models import (
    ModelAdapter,
    ModelMessage,
    ModelReasoningDelta,
    ModelResponse,
    ModelSettings,
    ModelSpec,
    ModelStreamFinished,
    ModelTextDelta,
    ModelToolCall,
    ModelToolCallDelta,
    Usage,
    assemble_model_events,
)
from praxis.protocol.tools import ToolDefinition


def _tool_response(
    text: str,
    calls: tuple[tuple[str, str, dict[str, Any]], ...] = (),
    *,
    usage: tuple[int, int] = (0, 0),
    finish: str = "stop",
) -> ModelResponse:
    return ModelResponse(
        content=text,
        tool_calls=tuple(
            ModelToolCall(call_id=cid, name=name, arguments=args) for cid, name, args in calls
        ),
        usage=Usage(*usage),
        finish_reason=finish,
    )


def _sse_chunk(
    chunk_id: str,
    delta: dict[str, Any],
    *,
    finish: str | None = None,
    usage: dict[str, Any] | None = None,
) -> bytes:
    entry: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [],
    }
    if usage is not None:
        entry["usage"] = usage
    else:
        entry["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
    return f"data: {json.dumps(entry)}\n\n".encode()


def _sse_body(payload: dict[str, Any]) -> bytes:
    """把非流式 fixture 转成等价 SSE 帧:旧行为断言仍走真实流式路径。"""
    chunk_id = payload.get("id", "chatcmpl-1")
    frames: list[bytes] = []
    choices = payload.get("choices") or []
    if choices:
        choice = choices[0]
        message = choice.get("message") or {}
        delta: dict[str, Any] = {"role": "assistant"}
        if message.get("content") is not None:
            delta["content"] = message["content"]
        for key in ("reasoning_content", "reasoning"):
            if message.get(key):
                delta[key] = message[key]
        if message.get("tool_calls"):
            delta["tool_calls"] = [
                {"index": index, **call} for index, call in enumerate(message["tool_calls"])
            ]
        frames.append(_sse_chunk(chunk_id, delta))
        frames.append(_sse_chunk(chunk_id, {}, finish=choice.get("finish_reason")))
    if "usage" in payload:
        frames.append(_sse_chunk(chunk_id, {}, usage=payload["usage"]))
    frames.append(b"data: [DONE]\n\n")
    return b"".join(frames)


def _mock_transport(
    payload: dict[str, Any],
) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    body = _sse_body(payload)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler), seen


def _openai_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "list_dir", "arguments": "{}"},
                        },
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33},
    }
    payload.update(overrides)
    return payload


# --- build_request:合并只发生一次(B6 结构性预防) --------------------------------


def test_build_request_merges_provider_options_once() -> None:
    spec = ModelSpec(model_id="m", provider_options={"x": 1}, max_output_tokens=100)
    adapter = OpenAICompatAdapter(spec, api_key="k")
    req = adapter.build_request(
        [ModelMessage(role="user", content="hi")], [], ModelSettings(max_output_tokens=200)
    )
    assert req.provider_options == {"x": 1} and req.max_output_tokens == 200
    assert req.model == "m"
    assert req.temperature is None
    assert len(req.messages) == 1 and req.tools == ()


def test_build_request_falls_back_to_spec_max_output_tokens() -> None:
    spec = ModelSpec(model_id="m", max_output_tokens=100)
    adapter = OpenAICompatAdapter(spec, api_key="k")
    req = adapter.build_request([], [], ModelSettings(temperature=0.3))
    assert req.max_output_tokens == 100
    assert req.temperature == 0.3
    assert dict(req.provider_options) == {}


def test_build_request_copies_provider_options() -> None:
    options: dict[str, Any] = {"extra_body": {"x": 1}}
    spec = ModelSpec(model_id="m", provider_options=options)
    adapter = OpenAICompatAdapter(spec, api_key="k")
    req = adapter.build_request([], [], ModelSettings())
    assert isinstance(req.provider_options, dict)
    options["extra_body"] = {"x": 2}  # 顶层键改动不影响已构建的 WireRequest(浅拷贝)
    assert req.provider_options == {"extra_body": {"x": 1}}


def test_build_request_pins_canonical_serialized_json() -> None:
    # D2 前置:真正出站文本一次定型,键序稳定、无空白(记账只测这一份)。
    spec = ModelSpec(
        model_id="alias", remote_model_id="real/model", base_url="https://unit.test/v1"
    )
    adapter = OpenAICompatAdapter(spec, api_key="k")
    req = adapter.build_request(
        [ModelMessage(role="user", content="hi")], [], ModelSettings(temperature=0.2)
    )
    assert req.model == "real/model"  # wire 名,不是本地别名
    assert req.wire_revision == "praxis-openai-wire-v1"
    body = json.loads(req.serialized_json)
    assert body["model"] == "real/model"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["max_tokens"] == 4096 and body["temperature"] == 0.2
    assert req.serialized_json == json.dumps(body, sort_keys=True, separators=(",", ":"))


def test_adapter_base_url_comes_only_from_spec() -> None:
    # 单一来源:构造器不再接受 base_url 参数,地址只从 ModelSpec 进入。
    adapter = OpenAICompatAdapter(
        ModelSpec(model_id="m", base_url="https://unit.test/v1"), api_key="k"
    )
    assert str(adapter._client.base_url).rstrip("/") == "https://unit.test/v1"
    with pytest.raises(TypeError):
        OpenAICompatAdapter(  # type: ignore[call-arg]
            ModelSpec(model_id="m"), api_key="k", base_url="https://second.test/v1"
        )


# --- complete:非流式解析(MockTransport,离线) ----------------------------------


def test_complete_parses_tool_calls() -> None:
    transport, seen = _mock_transport(_openai_payload())
    client = httpx.AsyncClient(transport=transport)
    adapter = OpenAICompatAdapter(
        ModelSpec(model_id="m", base_url="https://unit.test/v1"),
        api_key="k",
        http_client=client,
    )
    assert isinstance(adapter, ModelAdapter)
    req = adapter.build_request([ModelMessage(role="user", content="hi")], [], ModelSettings())
    response = asyncio.run(adapter.complete(req))
    assert response.tool_calls == (
        ModelToolCall(call_id="call_1", name="read_file", arguments={"path": "a.txt"}),
        ModelToolCall(call_id="call_2", name="list_dir", arguments={}),
    )
    assert response.content == ""  # content 为 None → ""
    assert response.usage == Usage(11, 22)
    assert response.finish_reason == "tool_calls"
    body = json.loads(seen[0].content)
    assert body["model"] == "m"
    assert body["max_tokens"] == 4096
    assert "tools" not in body  # 空 tools 省略
    assert "temperature" not in body  # None 省略


def test_complete_passes_provider_options_to_sdk_once() -> None:
    payload = _openai_payload(
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"},
            }
        ]
    )
    transport, seen = _mock_transport(payload)
    client = httpx.AsyncClient(transport=transport)
    spec = ModelSpec(
        model_id="m",
        base_url="https://unit.test/v1",
        provider_options={"extra_body": {"x": 1}},
        max_output_tokens=77,
    )
    adapter = OpenAICompatAdapter(spec, api_key="k", http_client=client)
    tool = ToolDefinition(name="read_file", description="read", input_schema={"type": "object"})
    req = adapter.build_request(
        [ModelMessage(role="user", content="hi")], [tool], ModelSettings(temperature=0.5)
    )
    response = asyncio.run(adapter.complete(req))
    assert response == ModelResponse(
        content="ok", tool_calls=(), usage=Usage(11, 22), finish_reason="stop"
    )
    body = json.loads(seen[0].content)
    assert body["x"] == 1  # extra_body 合并进请求体,只出现一次
    assert body["max_tokens"] == 77
    assert body["temperature"] == 0.5
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "read",
                "parameters": {"type": "object"},
            },
        }
    ]


def _text_payload() -> dict[str, Any]:
    return _openai_payload(
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"},
            }
        ]
    )


def test_build_request_rejects_wire_owned_provider_options() -> None:
    # B6 根因面:provider_options 不得覆盖 wire-owned 字段(不再有"谁赢"第二口径)。
    spec = ModelSpec(
        model_id="m",
        base_url="https://unit.test/v1",
        provider_options={"temperature": 0.9, "max_tokens": 5},
    )
    adapter = OpenAICompatAdapter(spec, api_key="k")
    with pytest.raises(ValueError, match="wire-owned field"):
        adapter.build_request(
            [ModelMessage(role="user", content="hi")],
            [],
            ModelSettings(temperature=0.2, max_output_tokens=100),
        )


def test_complete_omits_temperature_when_settings_none() -> None:
    # temperature 只来自 ModelSettings;None 时请求体不含该键。
    transport, seen = _mock_transport(_text_payload())
    client = httpx.AsyncClient(transport=transport)
    spec = ModelSpec(
        model_id="m", base_url="https://unit.test/v1", max_output_tokens=400
    )
    adapter = OpenAICompatAdapter(spec, api_key="k", http_client=client)
    req = adapter.build_request([], [], ModelSettings())
    asyncio.run(adapter.complete(req))
    body = json.loads(seen[0].content)
    assert "temperature" not in body
    assert body["max_tokens"] == 400


def test_complete_drops_malformed_tool_call_arguments_without_raising() -> None:
    # 畸形 arguments 由唯一装配点丢弃并留提示,不抛穿 turn(设计 §5.9)。
    payload = _openai_payload()
    payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "not-json{"
    transport, _ = _mock_transport(payload)
    client = httpx.AsyncClient(transport=transport)
    adapter = OpenAICompatAdapter(
        ModelSpec(model_id="m", base_url="https://unit.test/v1"),
        api_key="k",
        http_client=client,
    )
    req = adapter.build_request([ModelMessage(role="user", content="hi")], [], ModelSettings())
    response = asyncio.run(adapter.complete(req))
    assert response.tool_calls == (
        ModelToolCall(call_id="call_2", name="list_dir", arguments={}),
    )
    assert "[invalid tool call arguments dropped: 1]" in response.content


def test_complete_missing_usage_yields_zero_usage() -> None:
    payload = _openai_payload(
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hello"},
            }
        ],
    )
    payload.pop("usage")
    transport, _ = _mock_transport(payload)
    client = httpx.AsyncClient(transport=transport)
    adapter = OpenAICompatAdapter(
        ModelSpec(model_id="m", base_url="https://unit.test/v1"),
        api_key="k",
        http_client=client,
    )
    req = adapter.build_request([ModelMessage(role="user", content="hi")], [], ModelSettings())
    response = asyncio.run(adapter.complete(req))
    # provider 未给 usage:如实标注估算来源,而不是伪装成 provider 记账。
    assert response.usage == Usage(0, 0, source="estimated")
    assert response.content == "hello"
    assert response.tool_calls == ()


# --- H-2:complete 必须等于 stream 的同一装配路径 --------------------------------


def test_complete_equals_stream_assembly_for_openai_compat() -> None:
    """钉死生产 adapter:``complete(req)`` == ``assemble(collect(stream(req)))``。

    现在若有人在 ``complete()`` 里塞第二套聚合,全仓没有一条测试会红;这条
    在两个 provider adapter 上分别显式比较(同一 MockTransport 对每次请求返回
    同一 body,因此两条路径的输入完全相同)。
    """
    transport, _seen = _mock_transport(_openai_payload())
    adapter = OpenAICompatAdapter(
        ModelSpec(model_id="m", base_url="https://unit.test/v1"),
        api_key="k",
        http_client=httpx.AsyncClient(transport=transport),
    )
    req = adapter.build_request(
        [ModelMessage(role="user", content="hi")], [], ModelSettings()
    )

    async def both() -> tuple[ModelResponse, ModelResponse]:
        completed = await adapter.complete(req)
        streamed = assemble_model_events(await collect_events(adapter.stream(req)))
        return completed, streamed

    completed, streamed = asyncio.run(both())
    assert completed == streamed


# --- ScriptedAdapter:确定性驱动 --------------------------------------------------


def test_scripted_adapter_order_and_exhaustion() -> None:
    r1 = _tool_response("first", (("c1", "read_file", {"path": "a"}),), usage=(1, 2))
    r2 = _tool_response("second")
    adapter = ScriptedAdapter([r1, r2])
    assert isinstance(adapter, ModelAdapter)

    async def drive() -> None:
        req = adapter.build_request(
            [ModelMessage(role="user", content="go")], [], ModelSettings(max_output_tokens=64)
        )
        assert adapter.last_request is req
        assert req.max_output_tokens == 64
        # complete 是唯一装配点的薄门面,不再返回剧本对象本体但内容等价。
        assert await adapter.complete(req) == r1
        next_req = adapter.build_request([], [], ModelSettings())
        assert await adapter.complete(next_req) == r2
        with pytest.raises(ScriptExhausted):
            await adapter.complete(adapter.build_request([], [], ModelSettings()))

    asyncio.run(drive())


def test_scripted_stream_round_trips_through_assembly() -> None:
    """剧本 → 事件帧 → 同一 assemble:脚本驱动的验收与生产共享装配路径。"""
    original = ModelResponse(
        content="hello",
        tool_calls=(ModelToolCall(call_id="c1", name="read_file", arguments={"path": "a"}),),
        usage=Usage(3, 4),
        finish_reason="tool_calls",
        reasoning="thinking",
    )
    adapter = ScriptedAdapter([original])
    req = adapter.build_request([], [], ModelSettings())

    async def drive() -> None:
        events = await collect_events(adapter.stream(req))
        assert [type(event) for event in events] == [
            ModelReasoningDelta,
            ModelTextDelta,
            ModelToolCallDelta,
            ModelStreamFinished,
        ]
        assert assemble_model_events(events) == original

    asyncio.run(drive())


def test_scripted_build_request_pins_deterministic_wire_json() -> None:
    """R-T2-3:scripted 也能被测量——同一输入必得同一份非空出站文本。"""
    adapter = ScriptedAdapter([_tool_response("go")])
    call = ModelToolCall(call_id="c1", name="read_file", arguments={"path": "a"})
    messages = [ModelMessage(role="assistant", content="", tool_calls=(call,))]
    tool = ToolDefinition(name="read_file", description="read", input_schema={"type": "object"})
    first = adapter.build_request(messages, [tool], ModelSettings())
    second = adapter.build_request(messages, [tool], ModelSettings())
    assert first.serialized_json and first.serialized_json == second.serialized_json
    assert first.wire_revision == "praxis-scripted-wire-v1"
    assert '"tool_calls"' in first.serialized_json
    assert measure_request(first).count > 0


def test_scripted_adapter_delay_paces_completion() -> None:
    adapter = ScriptedAdapter([_tool_response("slow")], delay_seconds=0.05)
    req = adapter.build_request([], [], ModelSettings())
    started = time.monotonic()
    asyncio.run(adapter.complete(req))
    assert time.monotonic() - started >= 0.04


def test_openai_injected_http_client_cannot_enable_redirects() -> None:
    requests: list[str] = []

    def receive(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(307, headers={"Location": "/another-endpoint"})

    async def drive() -> None:
        spec = ModelSpec(model_id="local", base_url="http://127.0.0.1/v1")
        async with httpx.AsyncClient(transport=httpx.MockTransport(receive), follow_redirects=True) as client:
            with pytest.raises(ValueError, match="disable redirects"):
                OpenAICompatAdapter(spec, api_key="fixture", http_client=client)
            client.follow_redirects = False
            adapter = OpenAICompatAdapter(spec, api_key="fixture", http_client=client)
            req = adapter.build_request([], [], ModelSettings())
            client.follow_redirects = True
            with pytest.raises(httpx.LocalProtocolError, match="disable redirects"):
                await adapter.complete(req)

    asyncio.run(drive())
    assert requests == []


def test_ollama_does_not_follow_redirects_even_with_opted_in_http_client() -> None:
    requests: list[str] = []

    def receive(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(307, headers={"Location": "/another-endpoint"})

    async def drive() -> None:
        spec = ModelSpec(model_id="local", provider="ollama", base_url="http://127.0.0.1")
        async with httpx.AsyncClient(transport=httpx.MockTransport(receive), follow_redirects=True) as client:
            adapter = OllamaAdapter(spec, http_client=client)
            with pytest.raises(httpx.HTTPStatusError) as failure:
                await adapter.complete(adapter.build_request([], [], ModelSettings()))
            assert failure.value.response.status_code == 307

    asyncio.run(drive())
    assert requests == ["/api/chat"]


# --- base:唯一序列化点 ------------------------------------------------------------


def test_to_openai_messages_roles_and_tool_fields() -> None:
    call = ModelToolCall(call_id="c1", name="read_file", arguments={"path": "a.txt"})
    messages = [
        ModelMessage(role="system", content="sys"),
        ModelMessage(role="user", content="hi"),
        ModelMessage(role="assistant", content="", tool_calls=(call,)),
        ModelMessage(role="tool", content="result", tool_call_id="c1"),
    ]
    out = to_openai_messages(messages)
    assert out[0] == {"role": "system", "content": "sys"}
    assert "tool_calls" not in out[1] and "tool_call_id" not in out[1]
    assert out[2]["role"] == "assistant"
    assert out[2]["tool_calls"] == [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
        }
    ]
    assert isinstance(out[2]["tool_calls"][0]["function"]["arguments"], str)
    assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"]) == {"path": "a.txt"}
    assert out[3]["tool_call_id"] == "c1"
    assert out[3]["content"] == "result"


def test_to_openai_tools_thaws_input_schema() -> None:
    tool = ToolDefinition(
        name="read_file",
        description="Read a file.",
        input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
    )
    (entry,) = to_openai_tools([tool])
    assert entry["type"] == "function"
    function = entry["function"]
    assert function["name"] == "read_file"
    assert function["description"] == "Read a file."
    assert function["parameters"] == {
        "type": "object",
        "properties": {"path": {"type": "string"}},
    }
    assert type(function["parameters"]) is dict  # thaw 后为可变 plain dict


def test_to_openai_helpers_are_pure_empty_inputs() -> None:
    assert to_openai_messages([]) == []
    assert to_openai_tools([]) == []
