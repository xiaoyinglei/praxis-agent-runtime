"""Phase 5 public ingress, detached execution and provider wire acceptance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from praxis.interfaces.sdk import HostJobs, ItemKind, open_channels, open_session_controls
from tests.praxis.test_channel_ingress import _GITHUB_SECRET, _github, _post, _serve
from tests.praxis.test_channel_outbox import _host, _remote_server, _setup, _wait


def test_signed_input_produces_one_notification_at_the_bound_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread_id = "source-thread"
    marker = "this transcript belongs only to the workspace"
    bearer = "synthetic-provider-bearer"
    monkeypatch.setenv("TEST_OUTBOX_SIGNER", _GITHUB_SECRET)
    monkeypatch.setenv("TEST_OUTBOX_TOKEN", bearer)
    _setup(tmp_path, outbound_principal="42")

    with _serve(tmp_path) as ingress:
        raw, headers = _github(text=marker)
        assert _post(ingress, "github", (raw + b" ", headers)).status_code == 401
        assert _post(ingress, "github", _github(principal=11)).status_code == 403
        assert _post(ingress, "github", _github(repository="team/other")).status_code == 403
        assert _post(ingress, "github", _github(number=10)).status_code == 403
        receipt = _post(ingress, "github", (raw, headers))
        assert receipt.status_code == 200
        accepted = receipt.json()
        assert accepted["status"] == "accepted"
        aliased = _post(ingress, "github", _github(delivery="transport-alias", text=marker))
        assert aliased.status_code == 200 and aliased.json() == accepted
        assert _post(ingress, "github", _github(delivery="transport-alias", text="changed")).status_code == 409

    controls = open_session_controls(tmp_path, thread_id=thread_id)
    channels = open_channels(tmp_path)
    try:
        queued = HostJobs(controls).list("queued")
        assert [job.job_id for job in queued] == [accepted["job_id"]]
        assert controls.turns() == []
        with _remote_server() as (remote, port):
            remote.actor = 42
            with _host(tmp_path, port) as host:
                assert remote.delivered.wait(8)
                _wait(lambda: any(record["state"] == "sent" for record in channels.outbox.list()))
            assert host.returncode == 0

            (delivery,) = channels.outbox.list()
            (turn,) = controls.turns()
            assert turn.status == "completed"
            assert delivery["destination"] == "github:team/app:9"
            assert delivery["thread_id"] == thread_id and delivery["turn_id"] == turn.turn_id
            assert delivery["state"] == "sent" and delivery["remote_id"] == "700"
            items = controls.items()
            (source,) = [item for item in items if item.item_id == delivery["source_item_id"]]
            assert source.kind == "turn_status" and source.turn_id == turn.turn_id
            assert [item.payload["text"] for item in items if item.kind == ItemKind.USER_MESSAGE] == [marker]
            assert remote.requests == [
                ("GET", "/user"), ("POST", "/repos/team/app/issues/9/comments"),
            ]
            assert remote.post_count() == len(remote.accepted) == 1
            assert marker not in remote.accepted[0]["body"]
            host_log = tmp_path / ".praxis" / "praxis.sqlite.host.log"
            log = host_log.read_text()
            assert marker not in log and bearer not in log
            print(json.dumps({
                "thread_id": thread_id, "turn_id": turn.turn_id, "job_id": accepted["job_id"],
                "item": [source.seq, source.kind], "host_exit": host.returncode,
                "provider_requests": remote.requests,
            }))
    finally:
        channels.close()
        controls.close()
