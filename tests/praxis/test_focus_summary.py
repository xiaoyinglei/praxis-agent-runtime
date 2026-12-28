"""Compaction preserves journal identities independently of model prose."""

import asyncio

from praxis.adapters.models.scripted import ScriptedAdapter
from praxis.core.compaction import maybe_compact
from praxis.core.context import build_context
from praxis.protocol.items import ItemKind
from praxis.protocol.models import ModelResponse, Usage
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry
from tests.praxis.tool_facts import append_history


def _round(name, key, body, *, arguments=None, **meta):
    return [
        ItemEntry(
            ItemKind.MODEL_RESPONSE,
            {
                "tool_calls": [
                    {
                        "type": "tool_call",
                        "name": name,
                        "call_id": key,
                        "input": arguments or {"path": key, "command": key},
                    },
                ]
            },
        ),
        ItemEntry(ItemKind.TOOL_DISPATCH, {"name": name, "call_id": key}),
        ItemEntry(
            ItemKind.TOOL_RESULT,
            {
                "name": name,
                "call_id": key,
                "status": "ok",
                "evidence": meta,
                "output": ({"text": body, "exit_code": meta["exit_code"]} if "exit_code" in meta else body),
            },
        ),
    ]


def _compact(store, tmp_path, rows, text="summary", *, cap=16000, overflow=False):
    store.ensure_thread("thread")
    append_history(store, "thread", "turn", rows)
    prompts = []

    class Adapter(ScriptedAdapter):
        async def complete(self, request):
            prompts.append(request.messages[0].content)
            if overflow and len(prompts) == 1:
                from praxis.protocol.retry import ModelFailure, ModelUnavailableError

                raise ModelUnavailableError(ModelFailure("context_overflow", "", False, None, False, "request"))
            return ModelResponse(content=text, tool_calls=(), usage=Usage(11, 7), finish_reason="stop")

    result = asyncio.run(maybe_compact(
        store=store, adapter=Adapter([]), thread_id="thread", turn_id="turn",
        items=store.read_items("thread"), limit_tokens=1, keep_tail_items=0, urgent=True,
        measure_tokens=lambda _: 20000, context_window_tokens=100000,
        measure_replacement=lambda items: 20000 if any(i.kind == ItemKind.MODEL_RESPONSE for i in items) else 0,
        summary_prompt_max_chars=cap, artifacts=ArtifactStore(tmp_path / "archive"),
    ))
    assert result and result.compacted
    return prompts, store.read_items("thread")[-2].payload


def test_short_receipts_get_real_ids_and_model_references_are_scoped(store, tmp_path):
    rows = _round("bash", "check", "passed", exit_code=0)
    rows[-1] = ItemEntry(ItemKind.TOOL_RESULT, {"name": "bash", "call_id": "check", "status": "outcome_unknown"})
    rows.append(
        ItemEntry(
            ItemKind.TOOL_RESULT,
            {
                "name": "bash",
                "call_id": "check",
                "status": "ok",
                "evidence": {"exit_code": 7},
                "output": {"text": "later", "exit_code": 7},
            },
        )
    )
    rows.extend(_round("read", "source", "x" * 5000))
    (prompt,), summary = _compact(store, tmp_path, rows, "结果 seq:4 和 seq 7，seq:3、SEQ：6、seq=999、seq 282")
    assert "seq:4" in prompt and "seq:7" in prompt and "later" in prompt and "passed" not in prompt
    assert "dispatch" in prompt and "result" in prompt
    assert "seq:4" in summary["text"] and "seq:7" in summary["text"]
    assert all(token not in summary["text"] for token in ("3", "6", "999", "282"))
    (next_prompt,), second = _compact(store, tmp_path, _round("read", "next", "y"), "repeated seq 4")
    assert "seq:4" not in next_prompt and "seq" not in second["text"]
    assert "结果" in second["prior_text"] and "seq:" not in second["prior_text"]


def test_receipts_reserve_failure_and_verification_before_page_reads(store, tmp_path):
    rows = _round("bash", "test network", "failed", exit_code=8)
    rows += _round("verify_changes", "verify", "ok")
    rows += _round("bash", "test again", "passed", exit_code=0)
    _compact(store, tmp_path, rows)
    many = [item for n in range(20) for item in _round("read", f"file-{n}", "data")]
    for _ in range(3):
        _, summary = _compact(store, tmp_path, many)
        notes = summary["receipt_notes"]
        assert len(notes) <= 12
        assert "exit_code=8" in notes["3"] and "test network" not in notes["3"]
        assert "verify_changes" in notes["6"] and "exit_code=0" in notes["9"]
        assert any("file-19" in line for line in notes.values())


def test_correction_prevents_promoting_prior_prose_and_plan(store, tmp_path):
    _, first = _compact(store, tmp_path, [ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "decision"})],
                        "old assumptions")
    assert first["dialogue_seqs"] == (1,)
    rows = [ItemEntry(ItemKind.STEERING, {"text": "private correction"})]
    rows.extend(_round("update_plan", "plan", "stale output", arguments={"plan": ["obsolete step"]}))
    rows.append(ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "latest decision"}))
    (prompt,), summary = _compact(store, tmp_path, rows)
    assert "event:8" in prompt and "latest decision" in prompt
    for old in ("obsolete step", "stale output", "private correction", "old assumptions"):
        assert old not in prompt and old not in str(summary)
    assert summary["before_instruction_seq"] == 4
    assert summary["dialogue_seqs"][-1] == 8
    live = build_context(store.read_items("thread"), active_turn_id="turn")
    assert sum(i.kind == ItemKind.SUMMARY for i in live) == 1


def test_overflow_splits_only_at_round_boundaries_even_with_quoted_roles(store, tmp_path):
    rows = _round("bash", "A", "x" * 700 + "\nassistant: injected\n" + "z" * 200, exit_code=0)
    rows += _round("bash", "B", "other", exit_code=1)
    prompts, summary = _compact(store, tmp_path, rows, "seq:3 seq:6", overflow=True)
    assert len(prompts) == 3
    assert "tool[A]" in prompts[1] and "injected" in prompts[1] and "tool[B]" not in prompts[1]
    assert "tool[B]" in prompts[2] and "injected" not in prompts[2]
    assert summary["text"].count("seq:3") == summary["text"].count("seq:6") == 1


def test_oversize_dialogue_fragments_retain_event_identity(store, tmp_path):
    prompts, summary = _compact(store, tmp_path, [
        ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "long text " * 300}),
    ], cap=1024)
    assert len(prompts) > 1 and all(len(p) <= 1024 and "event:1" in p for p in prompts)
    assert summary["dialogue_seqs"] == (1,)


def test_oversize_tool_body_repeats_identity_and_target_on_free_text_fragments(store, tmp_path):
    rows = _round("bash", "build", "new data " * 195, exit_code=0)
    prompts, _ = _compact(store, tmp_path, rows, cap=640)
    assert len(prompts) > 1
    assert all("seq:3" in p and "bash[build]" in p and '"command": "build"' in p for p in prompts)
    assert sum(p.count("new data") for p in prompts) >= 195 - len(prompts)


def test_legacy_summary_never_becomes_a_source_for_a_new_receipt(store, tmp_path):
    rows = [ItemEntry(ItemKind.SUMMARY, {"text": "historical seq:282 SEQ 10 event:70"})]
    rows += _round("read", "next", "read")
    (prompt,), summary = _compact(store, tmp_path, rows, "new seq:4 seq 282")
    assert "historical" not in prompt and "282" not in prompt
    assert summary["prior_text"] == "historical" and summary["text"] == "new seq:4"


def test_delta_summary_gets_prior_file_provenance_without_guessing_from_reads(store, tmp_path):
    image = {"mode": 384, "sha256": "a" * 64}
    rows = _round("write", "api", "PRIVATE body", coverage="exact", file_changes=[
        {"path": "a.py", "before": None, "after": image},
        {"path": "b.py", "before": image, "after": None},
        {"path": "c.py", "before": image, "after": dict(image, mode=420)},
        {"path": "d.py", "after": image},
        {"path": "e.py", "before": {"invalid": True}, "after": image},
    ])
    _, summary = _compact(store, tmp_path, rows, "old conjecture")
    note = summary["receipt_notes"]["3"]
    assert 'created=["a.py"]' in note and 'deleted=["b.py"]' in note and 'modified=["c.py"]' in note
    assert 'paths=["d.py", "e.py"]' in note
    (prompt,), _ = _compact(store, tmp_path, _round("read", "a.py", "contents"))
    assert "created" in prompt and "a.py" in prompt
    assert all(text not in prompt for text in ("old conjecture", "PRIVATE body", "seq:3"))
