"""Recovery must agree across views and preserve the user's last word."""

import json

import pytest
from typer.testing import CliRunner

from praxis.core.compaction import find_compacted_evidence
from praxis.core.context import build_context, checked_summary_text, elide_old_tool_outputs, to_messages
from praxis.core.context_window import ContextWindow, CorruptRetainedHistoryError
from praxis.core.tool_discovery import DISCOVER
from praxis.core.working_state import WorkingState
from praxis.interfaces.cli.main import app
from praxis.protocol.items import ItemKind as K
from praxis.protocol.json import thaw_json
from praxis.sdk import open_reader
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry as E
from tests.praxis.test_focus_summary import _compact, _round
from tests.praxis.tool_facts import allow_permission, append_history


def test_old_ancestor_damage_rejects_descendants_and_matches_replay(store, tmp_path):
    for n in range(10):
        _compact(store, tmp_path, _round("read", str(n), f"proof-{n}"), f"handoff-{n}")
    entries = store.read_items("thread")
    target = [i for i in entries if i.kind == K.SUMMARY][1]
    store.transact(lambda c: c.execute("UPDATE items SET payload=? WHERE item_id=?", (
        json.dumps(dict(thaw_json(target.payload), text="tamper")), target.item_id,
    )))
    cold, full = [store.snapshot(lambda c, flag=flag: ContextWindow("thread").advance(c, "turn", replay=flag))[0]
                  for flag in (False, True)]
    assert cold == full
    assert [i.payload["text"] for i in full if i.kind == K.SUMMARY] == ["handoff-0"]
    assert "proof-1" in str(to_messages(cold))


@pytest.mark.parametrize("delete", [True, False])
def test_corrupt_original_cannot_be_treated_as_a_good_checkpoint(store, tmp_path, delete):
    _compact(store, tmp_path, [E(K.USER_MESSAGE, {"text": "keep"})] + _round("read", "a", "ok"))
    sql = "DELETE FROM items WHERE seq=1" if delete else """UPDATE items SET payload='{"text":"other"}' WHERE seq=1"""
    store.transact(lambda c: c.execute(sql))
    for flag in (False, True):
        with pytest.raises(CorruptRetainedHistoryError):
            store.snapshot(lambda c, flag=flag: ContextWindow("thread").advance(c, "turn", replay=flag))


def test_checked_references_preserve_paths_commands_and_drop_dispatch():
    text = "改 src/event2.py 和 seq3.py，执行 seq 1 10。证据 seq 264，错误 seq:282。"
    assert checked_summary_text(text, {264}) == "改 src/event2.py 和 seq3.py，执行 seq 1 10。证据 seq:264，错误 。"


def test_private_turn_handles_are_never_advertised_in_future_turn(store, tmp_path):
    _compact(store, tmp_path, _round("read", "x", "contents"), "historical seq:3")
    store.append_items("thread", "later", [E(K.USER_MESSAGE, {"text": "another request"})])
    items = build_context(store.read_items("thread"), active_turn_id="later")
    text = str(to_messages(items))
    assert "historical" in text and "seq:3" not in text and "artifact://" not in text


def test_output_with_embedded_scheme_cannot_expand_after_elision(store):
    store.ensure_thread("thread")
    digest = "artifact://" + "a" * 64
    append_history(store, "thread", "turn", _round("read", "x", ("artifact://bogus" * 400) + digest))
    text = to_messages(elide_old_tool_outputs(store.read_items("thread"), keep_last=0))[-1].content
    assert digest in text and len(text) < 256 and "bogus" not in text


def test_markdown_and_event_recovery_paginate_original_turn_without_private_fields(store, tmp_path):
    rows = [E(K.USER_MESSAGE, {"text": "goal"}), E(K.STEERING, {"text": "correction"})]
    rows += [E(K.MODEL_RESPONSE, {"content": f"decision-{n}", "reasoning": "SECRET"}) for n in range(35)]
    _compact(store, tmp_path, rows, "lossy handoff")
    store.append_items("thread", "other", [E(K.USER_MESSAGE, {"text": "NOT_THIS_TURN"})])
    art = ArtifactStore(tmp_path / "archive")

    def page(query):
        result = find_compacted_evidence(store, art, "thread", "turn", query)
        return result[2].decode() if result else ""

    assert "decision-0" not in page("history:")
    assert "before:14 history:" in page("history:")
    assert "decision-0" in page("before:14 history:")
    assert "decision-0" in page("event:3") and "SECRET" not in page("event:3")
    assert "correction" in page("task.md")
    assert not page("event:40")
    assert not page("event:9999999999999999999")
    assert not page("event:38")  # generated summaries never become original dialogue
    with open_reader(tmp_path, db_path=store.db_path) as reader:
        md = reader.markdown("turn")
    assert all(s in md for s in ("goal", "correction", "decision-0", "decision-34"))
    assert all(s not in md for s in ("SECRET", "NOT_THIS_TURN", "lossy handoff"))
    cli = CliRunner().invoke(app, ["log", "--markdown", "turn", "--db-path", str(store.db_path)])
    assert cli.exit_code == 0 and cli.output == md


def test_discovery_receipt_can_arrive_after_dispatch_snapshot(store):
    store.ensure_thread("thread")
    (decl,) = store.append_items(
        "thread",
        "turn",
        [
            E(
                K.MODEL_RESPONSE,
                {
                    "tool_calls": [{"type": "tool_call", "call_id": "a", "name": DISCOVER, "input": {}}],
                    "request": {"through_seq": 0, "tool_versions": {DISCOVER: "a" * 64}, "instruction_versions": {}},
                },
            )
        ],
    )
    (dispatch,) = store.append_items(
        "thread",
        "turn",
        [
            E(
                K.TOOL_DISPATCH,
                {
                    "permission": allow_permission(),
                    "call_id": "a",
                    "source": "builtin",
                    "name": DISCOVER,
                    "declaration_seq": decl.seq,
                },
            )
        ],
    )
    state = WorkingState("turn", store.read_items("thread"))
    store.append_items(
        "thread",
        "turn",
        [
            E(
                K.TOOL_RESULT,
                {
                    "declaration_seq": decl.seq,
                    "dispatch_id": dispatch.item_id,
                    "call_id": "a",
                    "name": DISCOVER,
                    "status": "ok",
                    "output": ["tool_x"],
                    "evidence": {"tool_versions": {"tool_x": "a" * 64}},
                },
            )
        ],
    )
    items = store.read_items("thread")
    state.observe(items)
    assert state.discoveries.loaded == WorkingState("turn", items).discoveries.loaded == {"tool_x": "a" * 64}


@pytest.mark.parametrize("query", ["task.md", "history:", "before:50 history:", "event:2"])
def test_turn_local_pages_never_reenter_shared_history(store, query):
    from praxis.core.compaction import _evidence_records, _summary_prompt

    store.ensure_thread("thread")
    rows = [E(K.USER_MESSAGE, {"text": "first"}), E(K.STEERING, {"text": "SECRET correction"})]
    rows += _round("read_artifact", "p", "SECRET correction", arguments={"find": query})
    append_history(store, "thread", "turn", rows)
    assert "SECRET" in str(to_messages(store.read_items("thread")))
    store.append_items("thread", "later", [E(K.USER_MESSAGE, {"text": "second"})])
    items = build_context(store.read_items("thread"), active_turn_id="later")
    messages = to_messages(items)
    assert "SECRET" not in str(messages) and any(m.result and m.result.call_id == "p" for m in messages)
    assert "SECRET" not in _summary_prompt(items)
    assert not _evidence_records(items)


def test_journal_shows_public_transition_and_verdict_only(store):
    from praxis.core.journal import journal_markdown

    store.ensure_thread("thread")
    store.append_items(
        "thread",
        "turn",
        [
            E(K.TURN_STATUS, {"from": "running", "to": "paused", "reason": "approval"}),
            E(
                K.APPROVAL_DECISION,
                {"request_seq": 2, "decision": "deny", "input_hash": "SECRET", "authorization_seq": 99},
            ),
        ],
    )
    md = journal_markdown(store.read_items("thread"))
    assert "running -> paused reason=approval" in md and "request_seq=2 verdict=deny" in md
    assert "SECRET" not in md and "authorization_seq" not in md


def test_literal_query_can_recover_file_named_task_md(store, tmp_path):
    _compact(store, tmp_path, _round("read", "task.md", "contents from disk"))
    receipt = find_compacted_evidence(store, ArtifactStore(tmp_path / "archive"), "thread", "turn", "arg:task.md")
    assert receipt and b"contents from disk" in receipt[2]


def test_thirty_windows_keep_controls_and_retrieve_evicted_decision(store, tmp_path):
    art = ArtifactStore(tmp_path / "archive")
    warm = ContextWindow("thread")
    for n in range(30):
        rows = []
        if n == 0:
            rows += [E(K.USER_MESSAGE, {"text": "initial"}), E(K.MODEL_RESPONSE, {"content": "ARCH-72"})]
        if n in (1, 9, 17):
            rows.append(E(K.STEERING, {"text": f"change-{n}"}))
        rows += _round("read", str(n), f"file-{n}")
        _compact(store, tmp_path, rows, f"partial {n} " + "z" * 180)
        live = store.snapshot(lambda c: warm.advance(c, "turn"))[0]
        cold, full = [store.snapshot(lambda c, flag=flag: ContextWindow("thread").advance(c, "turn", replay=flag))[0]
                      for flag in (False, True)]
        assert live == cold == full
        text = str(to_messages(live))
        assert "initial" in text and all(f"change-{i}" in text for i in (1, 9, 17) if i <= n)
    assert "ARCH-72" not in text
    decision = find_compacted_evidence(store, art, "thread", "turn", "event:2")
    assert decision and b"ARCH-72" in decision[2]


def test_resume_recovers_latest_rejection_and_only_unspent_continuation(store):
    from praxis.core.request_capacity import RequestCapacity

    def restored():
        state = RequestCapacity.restore(store.read_items("thread"))
        continuation = state.take_continuation()
        assert not state.take_continuation()
        return state.summary_failures, state.rejected_wire_digest, continuation

    store.ensure_thread("thread")
    store.append_items("thread", "turn", [E(K.COMPACTION_BOUNDARY, {})])
    assert restored() == (0, None, True)
    store.append_items("thread", "turn", [E(K.MODEL_BUDGET_CLAIM, {"purpose": "sampling"})])
    assert restored() == (0, None, False)
    store.append_items("thread", "turn", [
        E(K.CONTEXT_DIAGNOSTIC, {"reason": "summary_rejected", "wire": value}) for value in ("old", "recent")
    ])
    assert restored() == (2, "recent", False)
