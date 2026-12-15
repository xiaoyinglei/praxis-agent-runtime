"""Full-history, SQLite, compaction and CLI must agree on one declaration window."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from praxis.core.compaction import _evidence_records, _without_interleaved_windows, find_compacted_evidence
from praxis.core.compensation import unclosed_windows
from praxis.core.context import pair_tool_results
from praxis.core.delivery import review_coverage
from praxis.interfaces.cli import app
from praxis.protocol.json import thaw_json
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry, Store
from praxis.store.tool_state import read_declared_call_tx
from praxis.store.verify import verify_store


def _append(store: Store, turn: str, kind: str, **data):
    item, = store.append_items("thread", turn, [ItemEntry(kind, data)])
    return item


def _declare(store: Store, turn: str):
    return _append(store, turn, "model_response", tool_calls=[
        {"call_id": "c", "name": "read", "arguments": {"path": "same.txt"}},
    ]).seq


def _dispatch(store: Store, turn: str, seq: int):
    return _append(store, turn, "tool_call", window_seq=seq, call_id="c", tool_name="read", source="builtin").item_id


def _finish(store: Store, turn: str, seq: int, dispatch: str, status: str = "ok"):
    return _append(store, turn, "tool_result", call_id="c", tool_name="read",
                   window_seq=seq, dispatch_item_id=dispatch, status=status)


@pytest.mark.parametrize("tool,status", [("bash", "ok"), ("run_python", "error")])
@pytest.mark.parametrize("fault", [None, "missing", "checkpoint", "session", "paths", "pending", "turn", "digest"])
def test_only_exact_empty_command_receipts_cover_a_dispatch(store: Store, tool: str, status: str, fault: str | None):
    window = _append(store, "t", "model_response", tool_calls=[{"call_id": "c", "name": tool, "arguments": {}}])
    ref = dict(tool_name=tool, call_id="c", window_seq=window.seq)
    checkpoint = dict(checkpoint_id="a" * 40, tree="b" * 40, trigger="pre_write", origin_id="test",
                      protected=[".git"], unsupported=[])
    dispatch = _append(store, "t", "tool_call", **ref, source="builtin", workspace_writable=True,
                       effects=["execute_process", "write_workspace"], checkpoint=checkpoint)
    digest = "d" * 64
    receipt = dict(
        session_id="cmd_" + dispatch.item_id, checkpoint_id=checkpoint["checkpoint_id"], workspace="/tmp/work",
        bundle_id=digest, bundle_artifact="artifact://" + digest, bundle_paths=[], source_bundle=None,
        preimages={}, postimages={}, diff_preview="", diff_truncated=False,
    )
    if fault == "session":
        receipt["session_id"] = "cmd_other"
    if fault == "checkpoint":
        receipt["checkpoint_id"] = "c" * 40
    if fault == "paths":
        receipt["bundle_paths"] = ["output.py"]
    if fault != "missing":
        _append(store, "other" if fault == "turn" else "t", "workspace_bundle", **receipt)
    if fault == "digest":
        receipt["bundle_id"] = "e" * 64
    _append(store, "t", "tool_result", **ref, status=status, dispatch_item_id=dispatch.item_id,
            metadata=dict(receipt, state="completed", exit_code=int(status == "error"), timed_out=False,
                          bundle_collection_pending=fault == "pending"))
    assert review_coverage(store.read_items("thread")) == ("exact" if fault is None else "unknown")


@pytest.mark.parametrize("turn", ["first", "second"])
@pytest.mark.parametrize("missing", [False, True])
def test_interleaved_reuse_does_not_hide_a_missing_result(store: Store, turn: str, missing: bool) -> None:
    first = _declare(store, "first")
    one = _dispatch(store, "first", first)
    _append(store, "other", "user_message", text="unrelated")
    if not missing:
        _finish(store, "first", first, one)
    second = _declare(store, turn)
    two = _dispatch(store, turn, second)
    receipt = _finish(store, turn, second, two)
    items = store.read_items("thread")
    report = verify_store(store)
    assert report.ok == (not missing)
    if missing:
        assert any(one in p and "first" in p for p in report.problems)
    pending = unclosed_windows(items, {})
    assert [p.dispatch_item_id for p in pending] == ([one] if missing else [])
    compactable = {i.seq for i in _without_interleaved_windows(items)}
    assert {second, receipt.seq} <= compactable
    if not missing:
        assert first not in compactable


def test_old_dispatch_receipt_cannot_settle_a_retry(store: Store) -> None:
    window = _declare(store, "t")
    first = _dispatch(store, "t", window)
    _finish(store, "t", window, first, "error")
    second = _dispatch(store, "t", window)
    _finish(store, "t", window, first)
    hot = store.snapshot(lambda conn: read_declared_call_tx(conn, "t", "c", window))
    assert hot.dispatch_item_id == second and hot.result_seq is None
    assert pair_tool_results(store.read_items("thread"))[0] == {}
    assert [p.dispatch_item_id for p in unclosed_windows(store.read_items("thread"), {})] == [second]
    assert not verify_store(store).ok
    result = _finish(store, "t", window, second)
    assert pair_tool_results(store.read_items("thread"))[0]["t", window, "c"][0] == result.seq


def test_dual_operator_window_is_reconstructed_after_upgrade(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    store = Store(db)
    try:
        window = _append(store, "t", "operator_request", source="selected_skill_and_browser", tool_calls=[
            {"call_id": "a", "name": "invoke_skill"}, {"call_id": "b", "name": "share_browser"},
        ]).seq
        assert len(unclosed_windows(store.read_items("thread"), {})) == 2
        assert store.snapshot(lambda c: c.execute("SELECT COUNT(*) FROM tool_windows").fetchone()[0]) == 2
        _append(store, "t", "tool_result", window_seq=window, call_id="a", status="ok")
        store.transact(lambda c: c.execute("DELETE FROM tool_windows"))
        assert not verify_store(store).ok
        store.transact(lambda c: c.execute("UPDATE store_metadata SET value='1' WHERE key='tool_state_projection'"))
    finally:
        store.close()
    reopened = Store(db)
    try:
        assert verify_store(reopened).ok
        def read(key):
            return reopened.snapshot(lambda c: read_declared_call_tx(c, "t", key, window))
        assert read("a").result_seq == 2 and read("b").result_seq is None
    finally:
        reopened.close()


def test_compacted_receipt_reflects_resolution_and_its_origin(store: Store, tmp_path: Path) -> None:
    artifacts = ArtifactStore(tmp_path / "objects")
    window = _declare(store, "t")
    first = _dispatch(store, "t", window)
    _finish(store, "t", window, first, "outcome_unknown")
    settled = _finish(store, "t", window, first)
    other = _declare(store, "next")
    _finish(store, "next", other, _dispatch(store, "next", other))
    records = _evidence_records(store.read_items("thread"))
    digest = artifacts.put(b"\n".join(json.dumps(thaw_json(record)).encode() for record in records))
    _append(store, "next", "summary", evidence_artifact=f"artifact://{digest}")
    found = find_compacted_evidence(store, artifacts, "thread", "t", "same.txt")
    assert found and found[1] == settled.seq and json.loads(found[2])["payload"]["status"] == "ok"
    other_found = find_compacted_evidence(store, artifacts, "thread", "next", "same.txt")
    assert other_found and other_found[1] != settled.seq


def test_verify_selects_existing_database_without_initializing_a_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    runner = CliRunner()
    missing = runner.invoke(app, ["verify", "--workspace", str(workspace)])
    assert missing.exit_code != 0 and not (workspace / ".praxis").exists()
    db = tmp_path / "external.sqlite"
    store = Store(db)
    try:
        _dispatch(store, "t", _declare(store, "t"))
    finally:
        store.close()
    outcome = runner.invoke(app, ["verify", "--workspace", str(workspace), "--db-path", str(db)])
    assert outcome.exit_code == 1 and str(db) in outcome.output and "orphan" in outcome.output
    assert not (workspace / ".praxis").exists()



def test_late_write_does_not_reenter_delivery(store: Store, tmp_path: Path) -> None:
    from praxis.core.delivery import attributed_file_edits

    seq = _append(store, "t", "model_response", tool_calls=[{"call_id": "c", "name": "write"}]).seq
    payload = {"call_id": "c", "tool_name": "write", "source": "builtin", "window_seq": seq}
    first = _append(store, "t", "tool_call", **payload)
    _append(store, "t", "tool_call", **payload)
    _append(store, "t", "tool_result", **payload, status="ok", dispatch_item_id=first.item_id,
            metadata={"file_changes": [{"path": str(tmp_path / "manual"), "before": None,
                                       "after": {"sha256": "b" * 64, "mode": 0o644}}]})
    assert not attributed_file_edits(store.read_items("thread"), tmp_path)


@pytest.mark.parametrize("field", ["tool_name", "window_seq", "dispatch_item_id"])
def test_bad_reference_does_not_close_a_real_call(store: Store, field: str) -> None:
    window = _declare(store, "t")
    dispatch = _dispatch(store, "t", window)
    data = {"call_id": "c", "window_seq": window, "tool_name": "read", "dispatch_item_id": dispatch}
    data[field] = 4321 if field == "window_seq" else "invalid"
    _append(store, "t", "tool_result", **data)
    assert not pair_tool_results(store.read_items("thread"))[0]
    assert store.snapshot(lambda conn: read_declared_call_tx(conn, "t", "c", window)).result_seq is None
    assert not verify_store(store).ok


def test_evidence_query_lists_candidates_instead_of_choosing_by_filename(store: Store, tmp_path: Path) -> None:
    artifacts = ArtifactStore(tmp_path / "objects")
    seqs = []
    for _ in range(2):
        window = _declare(store, "t")
        seqs.append(_finish(store, "t", window, _dispatch(store, "t", window)).seq)
    records = _evidence_records(store.read_items("thread"))
    raw = b"\n".join(json.dumps(thaw_json(row)).encode() for row in records)
    _append(store, "t", "summary", evidence_artifact=f"artifact://{artifacts.put(raw)}")
    with pytest.raises(ValueError, match=f"seq:{seqs[0]}.*seq:{seqs[1]}"):
        find_compacted_evidence(store, artifacts, "thread", "t", "same.txt")
    first = find_compacted_evidence(store, artifacts, "thread", "t", f"seq:{seqs[0]}")
    assert first and first[1] == seqs[0]
