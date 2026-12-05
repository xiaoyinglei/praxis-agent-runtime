"""Read current CI evidence without changing the host's watch lifecycle."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

import pytest

from praxis.interfaces.sdk import ChannelForbiddenError, open_channels
from praxis.protocol.channel_delivery import CIRequest
from praxis.protocol.operations import CancellationToken
from tests.praxis.test_channel_outbox import _loopback_provider
from tests.praxis.test_channel_publication_ci import _DESTINATION, _SIGNING, _TOKEN, _register, _remote, _run, _signed

_OLD = "a" * 40
_NEW = "b" * 40


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_DELIVERY_SIGNER", _SIGNING)
    monkeypatch.setenv("TEST_DELIVERY_TOKEN", _TOKEN)


def _request(head: str = _OLD, *checks: str) -> CIRequest:
    return CIRequest(
        source_id="github", destination=_DESTINATION, principal="8", head_sha=head, checks=checks or ("7:unit",),
    )


def test_checks_observes_exact_audience_app_name_and_current_head(tmp_path: Path) -> None:
    channels = open_channels(tmp_path)
    try:
        _register(channels)
        channels.ci.watch(_request(_OLD, "7:unit", "8:unit", "7:different"))
        assert _signed(channels, "check_run", {"action": "completed", "check_run": _run(_OLD, 11)})["status"]

        result = channels.ci.checks(_request()).public()
        assert result["status"] == "passed"
        assert result["repository"] == "team/app"
        assert result["pull_request"] == 9
        assert result["expected_sha"] == result["observed_sha"] == _OLD
        assert result["checks"] == {"7:unit": "pass"}
        assert channels.ci.checks(_request(_OLD, "8:unit")).public()["checks"] == {"8:unit": "pending"}
        assert channels.ci.checks(_request(_OLD, "7:different")).public()["checks"] == {"7:different": "pending"}
        for identity in ("github:team/app:10", "github:team/other:9"):
            with pytest.raises(ChannelForbiddenError):
                channels.ci.checks(_request().model_copy(update={"destination": identity}))

        _signed(channels, "pull_request", {
            "action": "synchronize", "before": _OLD, "pull_request": {"number": 9, "id": 9, "head": {"sha": _NEW}},
        })
        # Starting another observer of a retired SHA must not resurrect old evidence.
        channels.ci.watch(_request().model_copy(update={"max_polls": 2}))
        _signed(channels, "check_run", {"action": "completed", "check_run": _run(_OLD, 12)})
        old = channels.ci.checks(_request())
        assert (old.status, old.observed_sha) == ("stale", _NEW)
        assert old.public()["checks"] == {}
        assert channels.ci.checks(_request(_NEW)).status == "pending"
        _signed(channels, "check_run", {"action": "completed", "check_run": _run(_NEW, 13)})
        assert channels.ci.checks(_request(_NEW)).status == "passed"
        assert all(watch["polls"] == 0 for watch in channels.ci.list())
        channels.revoke("github")
        with pytest.raises(ChannelForbiddenError):
            channels.ci.checks(_request(_NEW))
    finally:
        channels.close()


@pytest.mark.parametrize("existing_watch", [True, False])
def test_current_head_survives_watch_expiry_and_reopen(tmp_path: Path, existing_watch: bool) -> None:
    now = time.time()
    channels = open_channels(tmp_path)
    try:
        _register(channels)
        channels.ci._clock = lambda: now
        if existing_watch:
            channels.ci.watch(_request().model_copy(update={"ttl_seconds": 1}))
        _signed(channels, "pull_request", {
            "action": "synchronize", "before": _OLD, "pull_request": {"number": 9, "id": 9, "head": {"sha": _NEW}},
        })
        channels.ci.watch(_request().model_copy(update={"max_polls": 2, "ttl_seconds": 300}))
        _signed(channels, "check_run", {"action": "completed", "check_run": _run(_OLD, 12)})
    finally:
        channels.close()

    now += 2
    channels = open_channels(tmp_path)
    try:
        channels.ci._clock = lambda: now
        result = channels.ci.checks(_request())
        assert (result.status, result.observed_sha, result.checks) == ("stale", _NEW, ())
        assert channels.ci.checks(_request(_NEW)).status == "pending"
        now += 300
        # A delayed synchronize on a disconnected transition must not reset current HEAD.
        _signed(channels, "pull_request", {
            "action": "synchronize", "before": "c" * 40,
            "pull_request": {"number": 9, "id": 9, "head": {"sha": _OLD}},
        })
        result = channels.ci.checks(_request())
        assert (result.status, result.observed_sha, result.checks) == ("stale", _NEW, ())
        assert channels.ci.checks(_request(_NEW)).status == "not_observed"
    finally:
        channels.close()


def test_preupgrade_signed_sync_still_identifies_retired_sha(tmp_path: Path) -> None:
    channels = open_channels(tmp_path)
    try:
        _register(channels)
        _signed(channels, "pull_request", {
            "action": "synchronize", "before": _OLD, "pull_request": {"number": 9, "id": 9, "head": {"sha": _NEW}},
        })
        db_path = channels._store.db_path
    finally:
        channels.close()
    with sqlite3.connect(db_path) as db:
        db.execute("DROP TABLE channel_ci_heads")

    channels = open_channels(tmp_path)
    try:
        result = channels.ci.checks(_request())
        assert (result.status, result.observed_sha, result.checks) == ("stale", _NEW, ())
        channels.ci.watch(_request())
        _signed(channels, "check_run", {"action": "completed", "check_run": _run(_OLD, 21)})
        assert channels.ci.checks(_request()).status == "stale"
        assert channels.ci.checks(_request(_NEW)).status == "pending"
    finally:
        channels.close()


def test_cancelling_and_expiring_observers_preserve_the_watch(tmp_path: Path) -> None:
    with _remote(_OLD) as (remote, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            channels.ci.watch(_request())
            wait = channels.ci.wait_checks

            async def observe() -> None:
                token = CancellationToken()
                deadline = time.monotonic() + 10
                pending = asyncio.create_task(wait(_request(), deadline=deadline, cancellation=token))
                continued = asyncio.create_task(wait(_request(), deadline=deadline))
                await asyncio.sleep(0.02)
                assert not pending.done() and not continued.done()
                token.cancel()
                assert (await asyncio.wait_for(pending, timeout=1)).status == "cancelled"
                timed = await wait(_request(), deadline=time.monotonic() + 0.02)
                assert timed.status == "timed_out"
                assert channels.ci.list()[0]["polls"] == 0
                assert not remote.requests

                remote.runs = [_run(_OLD, 11)]
                assert await channels.ci.poll_one()
                completed = await asyncio.wait_for(continued, timeout=2)
                assert completed.status == "passed"
                assert completed.public()["checks"] == {"7:unit": "pass"}
                assert channels.ci.list()[0]["polls"] == 1

            asyncio.run(observe())
        finally:
            channels.close()


def test_polling_a_moved_pr_invalidates_old_green_before_the_webhook(tmp_path: Path) -> None:
    with _remote(_NEW) as (remote, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            now = time.time()
            channels.ci._clock = lambda: now
            channels.ci.watch(_request())
            _signed(channels, "check_run", {"action": "completed", "check_run": _run(_OLD, 11)})
            assert channels.ci.checks(_request()).status == "passed"

            assert asyncio.run(channels.ci.poll_one())
            result = channels.ci.checks(_request())
            assert (result.status, result.observed_sha, result.checks) == ("stale", _NEW, ())
            assert channels.ci.checks(_request(_NEW)).status == "pending"
            now += _request().ttl_seconds + 1
            expired = channels.ci.checks(_request())
            assert (expired.status, expired.observed_sha, expired.checks) == ("stale", _NEW, ())
            assert not remote.posts
        finally:
            channels.close()


def test_disconnected_signed_transition_needs_a_fresh_authorized_poll(tmp_path: Path) -> None:
    actual = "c" * 40
    with _remote(actual) as (remote, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)

            def sync(before: str, after: str) -> None:
                _signed(channels, "pull_request", {
                    "action": "synchronize", "before": before,
                    "pull_request": {"number": 9, "id": 9, "head": {"sha": after}},
                })

            sync("d" * 40, _OLD)
            channels.ci.watch(_request())
            _signed(channels, "check_run", {"action": "completed", "check_run": _run(_OLD, 10)})
            assert channels.ci.checks(_request()).status == "passed"
            sync(_NEW, actual)
            assert channels.ci.list()[0]["checks"] == {"7:unit": "pending"}
            assert channels.ci.watch(_request())["checks"] == {"7:unit": "pending"}
            sync(_OLD, _NEW)
            _signed(channels, "check_run", {"action": "completed", "check_run": _run(_NEW, 11)})

            blocked = channels.ci.checks(_request(_NEW))
            assert (blocked.status, blocked.observed_sha, blocked.checks) == ("pending", _NEW, ())
            assert not remote.requests

            assert asyncio.run(channels.ci.poll_one())
            stale = channels.ci.checks(_request(_NEW))
            assert (stale.status, stale.observed_sha, stale.checks) == ("stale", actual, ())
            _signed(channels, "check_run", {"action": "completed", "check_run": _run(actual, 12)})
            assert channels.ci.checks(_request(actual)).status == "passed"
        finally:
            channels.close()


@pytest.mark.parametrize("intervening_update", ["signed_return", "polled_return", "disconnected"])
def test_inflight_poll_cannot_overwrite_a_newer_head_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, intervening_update: str,
) -> None:
    middle = "c" * 40
    with _remote(_NEW) as (remote, port):
        provider = _loopback_provider(port)
        channels = open_channels(tmp_path, outbox_provider=provider)
        try:
            _register(channels)

            def sync(before: str, after: str) -> None:
                _signed(channels, "pull_request", {
                    "action": "synchronize", "before": before,
                    "pull_request": {"number": 9, "id": 9, "head": {"sha": after}},
                })

            sync("d" * 40, _OLD)
            channels.ci.watch(_request())
            real_poll = provider.poll_ci

            async def poll() -> None:
                ready = asyncio.Event()
                release = asyncio.Event()

                async def delayed(*args, **kwargs):
                    observation = await real_poll(*args, **kwargs)
                    if observation.head_sha == _NEW:
                        ready.set()
                        await release.wait()
                    return observation

                monkeypatch.setattr(provider, "poll_ci", delayed)
                pending = asyncio.create_task(channels.ci.poll_one())
                try:
                    await asyncio.wait_for(ready.wait(), timeout=3)
                    if intervening_update == "disconnected":
                        sync("e" * 40, middle)
                    else:
                        sync(_OLD, middle)
                    if intervening_update == "polled_return":
                        channels.ci.watch(_request(middle).model_copy(update={"max_polls": 2}))
                        remote.head = _OLD
                        assert await channels.ci.poll_one()
                    elif intervening_update == "signed_return":
                        sync(middle, _OLD)
                finally:
                    release.set()
                    assert await asyncio.wait_for(pending, timeout=3)

            asyncio.run(poll())
            exact = channels.ci.checks(_request())
            assert (exact.status, exact.observed_sha) == ("pending", _OLD)
            retired = channels.ci.checks(_request(_NEW))
            assert (retired.status, retired.observed_sha) == ("stale", _OLD)
        finally:
            channels.close()


def test_observed_pr_transition_invalidates_all_watches_at_the_prior_head(tmp_path: Path) -> None:
    start = "c" * 40
    with _remote(_NEW) as (_server, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            now = time.time()
            channels.ci._clock = lambda: now
            channels.ci.watch(_request(start))
            _signed(channels, "pull_request", {
                "action": "synchronize", "before": start, "pull_request": {"number": 9, "id": 9, "head": {"sha": _OLD}},
            })
            now += 1
            channels.ci.watch(_request())
            _signed(channels, "check_run", {"action": "completed", "check_run": _run(_OLD, 11)})
            assert channels.ci.checks(_request()).status == "passed"

            assert asyncio.run(channels.ci.poll_one())
            observed = channels.ci.checks(_request())
            assert (observed.status, observed.observed_sha) == ("stale", _NEW)
            assert {watch["head_sha"] for watch in channels.ci.list()} == {_NEW}
        finally:
            channels.close()
