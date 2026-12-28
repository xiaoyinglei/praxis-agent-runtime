"""A provider preview alone cannot close a Turn or authorize a tool call."""

import asyncio
from pathlib import Path

import pytest

from praxis.core.turn import _pending_response
from praxis.interfaces.sdk import ScriptedAdapter, open_session
from praxis.protocol.items import Item
from praxis.protocol.models import ModelResponse, ModelStreamFinished, ModelToolCallDelta, Usage
from tests.praxis.test_model_stream import _chunk, _stream_adapter, sse_transport


@pytest.mark.parametrize(("reason", "body", "status", "why"), [
    ("stop", "ok", "completed", "model_finished"),
    ("stop", "[invalid tool call arguments dropped: 1]", "completed", "model_finished"),
    ("length", "partial", "interrupted", "model_output_truncated"),
    ("content_filter", "partial", "failed", "model_content_filtered"),
    ("", "partial", "interrupted", "model_stream_incomplete"),
    ("stop", "  ", "failed", "empty_model_response"),
    ("tool_calls", "partial", "failed", "invalid_tool_calls"),
])
def test_candidate_requires_a_complete_answer(tmp_path: Path, reason: str, body: str, status: str, why: str) -> None:
    session = open_session(tmp_path, ScriptedAdapter([ModelResponse(body, (), Usage(1, 1), reason)]))
    try:
        result = asyncio.run(session.submit("answer"))
        assert (result.status, result.reason, result.output) == (status, why, body)
        assert session.result(result.turn_id).status == status
        response, = [i for i in session.items() if i.kind == "model_response"]
        assert response.payload["finish_reason"] == reason
        assert ("completion_input_seq" in response.payload) == (status == "completed")
    finally:
        session.close()


def test_openai_compat_stream_ends_without_finish_reason(tmp_path: Path) -> None:
    adapter = _stream_adapter(sse_transport([_chunk({"content": "partial"}), b"data: [DONE]\n\n"]))
    session = open_session(tmp_path, adapter)
    try:
        result = asyncio.run(session.submit("answer"))
        assert (result.status, result.reason) == ("interrupted", "model_stream_incomplete")
    finally:
        session.close()


@pytest.mark.parametrize("mixed", [True, False])
def test_invalid_tool_arguments_reject_the_entire_window(tmp_path: Path, mixed: bool) -> None:
    class BrokenStream(ScriptedAdapter):
        async def stream(self, req):
            if mixed:
                yield ModelToolCallDelta(0, "good", "write", '{"path":"bad","content":"unexpected"}')
            yield ModelToolCallDelta(1, "bad", "read", "{")
            yield ModelStreamFinished(Usage(1, 1), "tool_calls")

    session = open_session(tmp_path, BrokenStream([ModelResponse("end", (), Usage(1, 1), "stop")]))
    try:
        result = asyncio.run(session.submit("try tools"))
        assert not (tmp_path / "bad").exists()
        assert (result.status, result.reason) == ("failed", "invalid_tool_calls")
        assert not any(i.kind == "tool_dispatch" for i in session.items())
        response, = [i for i in session.items() if i.kind == "model_response"]
        assert response.payload["tool_calls"] == () and response.payload["invalid_calls"] == 1
    finally:
        session.close()


@pytest.mark.parametrize("reason", ["length", "content_filter", None, ""])
def test_legacy_incomplete_answer_cannot_be_recovered_as_a_candidate(reason: str | None) -> None:
    payload = {"content": "partial", "tool_calls": (), "completion_input_seq": 1}
    if reason is not None:
        payload["finish_reason"] = reason
    assert _pending_response([Item("i", "t", "r", 2, "model_response", payload, 1.0)]) is None


def test_confirm_resamples_after_truncation(tmp_path: Path) -> None:
    session = open_session(tmp_path, ScriptedAdapter([ModelResponse("partial", (), Usage(1, 1), "length")]),
                           thread_id="resample")
    try:
        first = asyncio.run(session.submit("answer"))
        assert first.status == "interrupted"
    finally:
        session.close()
    session = open_session(tmp_path, ScriptedAdapter([ModelResponse("complete", (), Usage(1, 1), "stop")]),
                           thread_id="resample")
    try:
        result = asyncio.run(session.resume(first.turn_id, confirm=True))
        assert (result.status, result.output) == ("completed", "complete")
        assert len([i for i in session.items() if i.kind == "model_response"]) == 2
    finally:
        session.close()
