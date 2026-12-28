"""Kill a real SQLite writer at the replacement transaction, then reopen it."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from praxis.adapters.models.scripted import ScriptedAdapter
from praxis.adapters.models.tokenization import measure_request
from praxis.core.compaction import find_compacted_evidence, maybe_compact
from praxis.core.context import to_messages
from praxis.core.context_window import ContextWindow
from praxis.protocol.items import ItemKind
from praxis.protocol.models import ModelResponse, ModelSettings, Usage
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry, Store
from tests.praxis.tool_facts import append_history


def _crash(path: Path, point: str) -> None:
    store = Store(path)
    store.ensure_thread("thread")
    append_history(
        store,
        "thread",
        "turn",
        [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "keep this requirement"}),
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "tool_calls": [
                        {"type": "tool_call", "call_id": "c", "name": "read", "input": {"path": "input.txt"}},
                    ]
                },
            ),
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "call_id": "c",
                    "name": "read",
                    "status": "ok",
                    "output": "original evidence " * 100,
                },
            ),
            ItemEntry(ItemKind.STEERING, {"text": "keep this correction"}),
        ],
    )
    original = store.read_items("thread")
    adapter = ScriptedAdapter([ModelResponse("replaced", (), Usage(1, 1), "stop")])

    saw_boundary = False

    def trace(sql: str) -> None:
        nonlocal saw_boundary
        if sql.startswith("INSERT INTO items") and "'compaction_boundary'" in sql:
            saw_boundary = True
        if sql == "COMMIT" and saw_boundary:
            path.with_suffix(".armed").touch()
            os.kill(os.getpid(), signal.SIGKILL)

    if point == "before":
        # Arm only after the seed transaction has committed. No budget claims
        # here, so the next writer transaction is the replacement itself.
        store.snapshot(lambda conn: conn.set_trace_callback(trace))
    result = asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id="thread", turn_id="turn", items=original,
        limit_tokens=1, urgent=True, artifacts=ArtifactStore(path.parent / "artifacts"),
        measure_tokens=lambda req: measure_request(req).count,
        measure_replacement=lambda live: measure_request(
            adapter.build_request(to_messages(live), (), ModelSettings(max_output_tokens=2048)),
        ).count,
    ))
    assert point == "after" and result and result.compacted
    os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.parametrize("point", ["before", "after"])
def test_kill_at_compaction_commit_keeps_history_and_receipt_index_atomic(tmp_path: Path, point: str) -> None:
    path = tmp_path / "history.sqlite"
    child = subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path('tests/praxis/acceptance/test_compaction_recovery.py', "
         "run_name='__main__')", str(path), point],
        cwd=Path(__file__).resolve().parents[3], capture_output=True, timeout=30,
    )
    assert child.returncode == -signal.SIGKILL, child.stderr
    assert path.with_suffix(".armed").exists() == (point == "before")
    assert list(ArtifactStore(path.parent / "artifacts").iter_digests())
    with closing(Store(path)) as store:
        items = store.read_items("thread")
        live, _ = store.snapshot(lambda conn: ContextWindow("thread").advance(conn, "turn"))
        projected = [m.content for m in to_messages(live)]
        assert projected[0] == "keep this requirement" and projected[-1] == "keep this correction"
        assert sum(i.kind == ItemKind.TOOL_RESULT for i in items) == 1
        assert sum(i.kind == ItemKind.SUMMARY for i in items) == int(point == "after")
        assert sum(i.kind == ItemKind.COMPACTION_BOUNDARY for i in items) == int(point == "after")
        count = store.snapshot(lambda c: c.execute("SELECT count(*) FROM compacted_receipts").fetchone()[0])
        assert count == int(point == "after")
        evidence = find_compacted_evidence(store, ArtifactStore(path.parent / "artifacts"), "thread", "turn", "seq:4")
        if point == "before":
            assert evidence is None and "original evidence" in projected[2]
        else:
            assert "replaced" in projected[1] and len(projected) == 3
            assert evidence and b"original evidence" in evidence[2]


if __name__ == "__main__":
    _crash(Path(sys.argv[1]), sys.argv[2])
