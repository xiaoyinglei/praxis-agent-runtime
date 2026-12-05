"""Version-bound local CI observation and explicitly approved publication."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import shlex
import signal
import subprocess
import sys
import threading
import time
from base64 import b64decode
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from praxis.adapters.channels.git_publication import GitPublication
from praxis.interfaces.sdk import (
    ChannelConflictError,
    ChannelForbiddenError,
    ChannelRegistration,
    CIRequest,
    PermissionPolicy,
    PublicationRequest,
    ToolRule,
    open_channels,
)
from praxis.tools.builtins.child_env import child_env
from tests.praxis.test_channel_outbox import _host, _loopback_provider, _wait

_REPO = "team/app"
_DESTINATION = "github:team/app:9"
_SIGNING = "synthetic-ci-webhook-secret"
_TOKEN = "synthetic-publication-token"


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_DELIVERY_SIGNER", _SIGNING)
    monkeypatch.setenv("TEST_DELIVERY_TOKEN", _TOKEN)


def _git(workspace: Path, *arguments: str) -> str:
    result = subprocess.run(["git", "-C", str(workspace), *arguments], check=True, capture_output=True, text=True)
    return result.stdout.strip()


def _repository(workspace: Path) -> str:
    _git(workspace, "init", "-b", "feature")
    _git(workspace, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "commit", "--allow-empty", "-m", "Approved test SHA")
    _git(workspace, "remote", "add", "origin", f"https://github.com/{_REPO}.git")
    return _git(workspace, "rev-parse", "HEAD")


def _register(channels, *, operations: list[str] | None = None, ceiling: dict | None = None) -> None:
    channels.register(ChannelRegistration.model_validate({
        "source": {
            "source_id": "github", "kind": "github", "repository": _REPO,
            "webhook_secret_env": "TEST_DELIVERY_SIGNER", "outbound_token_env": "TEST_DELIVERY_TOKEN",
            "outbound_principal": "10",
        },
        "routes": [{
            "destination": _DESTINATION, "thread_id": "delivery-thread", "grants": [
                {"principal": "8", "operations": operations or ["status", "open_pr", "push", "review_reply"]},
                {"principal": "10", "operations": ["evidence", "input"]},
            ],
        }],
        "ceiling": ceiling or {},
    }))


def _publication(**updates: Any) -> PublicationRequest:
    payload = {
        "source_id": "github", "destination": _DESTINATION, "principal": "8", "kind": "open_pr",
        "base": "main", "title": "Approved title", "body": "Approved body",
    }
    return PublicationRequest.model_validate({**payload, **updates})


def _signed(channels, event: str, data: dict) -> dict:
    data = {"repository": {"full_name": _REPO}, "sender": {"type": "Bot", "id": 10}, **data}
    raw = json.dumps(data, separators=(",", ":")).encode()
    signature = hmac.new(_SIGNING.encode(), raw, hashlib.sha256).hexdigest()
    return channels.receive(channels.receive_source("github"), {
        "X-GitHub-Event": event, "X-GitHub-Delivery": uuid4().hex, "X-Hub-Signature-256": "sha256=" + signature,
    }, raw, deadline=time.monotonic() + 3)


def _run(head: str, run_id: int, name: str = "unit") -> dict[str, Any]:
    return {
        "id": run_id, "head_sha": head, "app": {"id": 7}, "name": name,
        "status": "completed", "conclusion": "success", "pull_requests": [{"number": 9}],
    }


class _Remote:
    def __init__(self, head: str) -> None:
        self.head = head
        self.requests: list[tuple[str, str]] = []
        self.pulls: list[dict[str, Any]] = []
        self.replies: list[dict[str, Any]] = []
        self.runs: list[dict[str, Any]] = []
        self.hold_ack = False
        self.bad_ack_sha: str | None = None
        self.accepted = threading.Event()
        self.release_ack = threading.Event()
        self.comment_pull = 9
        self.review_comment: dict[str, Any] = {}
        self.review_reply: dict[str, Any] = {}
        self.base_sha: str | None = None

    @property
    def posts(self) -> list[str]:
        prefix = f"/repos/{_REPO}/"
        return [path.removeprefix(prefix) for method, path in self.requests if method == "POST"]


@contextmanager
def _remote(head: str, branch: str = "feature"):
    remote = _Remote(head)
    prefix = f"/repos/{_REPO}/"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def _reply(self, value: object, status: int = 200) -> None:
            raw = json.dumps(value).encode()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        def do_GET(self) -> None:
            remote.requests.append(("GET", self.path))
            path = self.path.removeprefix(prefix)
            if path == "/user":
                self._reply({"id": 10})
            elif path == f"git/ref/heads/{branch}":
                self._reply({"ref": f"refs/heads/{branch}", "object": {"sha": remote.head}})
            elif path == "pulls/9":
                self._reply({"head": {"sha": remote.head}, "base": {"sha": remote.base_sha}})
            elif path.startswith("commits/"):
                self._reply({"total_count": len(remote.runs), "check_runs": remote.runs})
            elif path.startswith("pulls?"):
                self._reply(remote.pulls)
            elif path.startswith("pulls/9/comments?"):
                self._reply(remote.replies)
            elif path == "pulls/comments/31":
                self._reply({
                    "id": 31, "commit_id": remote.head,
                    "pull_request_url": f"https://api.github.com/repos/{_REPO}/pulls/{remote.comment_pull}",
                    **remote.review_comment,
                })
            else:
                self._reply({}, 404)

        def do_POST(self) -> None:
            remote.requests.append(("POST", self.path))
            path = self.path.removeprefix(prefix)
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if path == "pulls":
                answer = {
                    "id": 701, "number": 9, "user": {"id": 10}, "title": request["title"], "body": request["body"],
                    "head": {"sha": remote.bad_ack_sha or remote.head, "ref": request["head"],
                             "repo": {"full_name": _REPO}},
                    "base": {"ref": request["base"], "repo": {"full_name": _REPO}},
                }
                remote.pulls.append(answer)
            elif path == "pulls/9/comments/31/replies":
                answer = {"id": 702, "user": {"id": 10}, "body": request["body"], "in_reply_to_id": 31,
                          "commit_id": remote.head, **remote.review_reply}
                remote.replies.append(answer)
            else:
                self._reply({}, 404)
                return
            remote.accepted.set()
            if remote.hold_ack:
                remote.release_ack.wait(8)
            self._reply(answer, 201)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield remote, server.server_port
        finally:
            remote.release_ack.set()
            server.shutdown()
            worker.join(timeout=6)


def test_ci_and_publication_have_local_operator_commands(tmp_path: Path) -> None:
    executable = str(Path(sys.executable).with_name("praxis"))
    for group in ("ci", "publication"):
        result = subprocess.run(
            [sys.executable, executable, "channels", group, "list", "--workspace", str(tmp_path)],
            capture_output=True, text=True, check=False, timeout=12,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == []


def test_old_head_green_never_changes_new_head_and_polls_are_finite(tmp_path: Path) -> None:
    old, new = "a" * 40, "b" * 40
    with _remote(new) as (remote, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            channels.ci.watch(CIRequest(
                source_id="github", destination=_DESTINATION, principal="8",
                head_sha=old, checks=("7:unit",), max_polls=2,
            ))
            assert _signed(channels, "check_run", {"action": "completed", "check_run": _run(old, 11)})["status"]
            assert channels.ci.list()[0]["checks"] == {"7:unit": "pass"}
            _signed(channels, "pull_request", {
                "action": "synchronize", "before": old, "pull_request": {"number": 9, "id": 9, "head": {"sha": new}},
            })
            _signed(channels, "check_run", {"action": "completed", "check_run": _run(old, 12)})
            remote.runs = [_run(old, 11), _run(new, 20, "different")]
            now = time.time()
            channels.ci._clock = lambda: now
            assert asyncio.run(channels.ci.poll_one())
            watch = channels.ci.list()[0]
            assert watch["head_sha"] == new and watch["checks"] == {"7:unit": "pending"}
            remote.runs.append(_run(new, 21))
            now += 3
            assert asyncio.run(channels.ci.poll_one())
            assert channels.ci.list()[0]["checks"] == {"7:unit": "pass"}
            now += 60
            assert not asyncio.run(channels.ci.poll_one())
            commit_paths = [path for method, path in remote.requests if method == "GET" and "/commits/" in path]
            assert len(commit_paths) == 2 and all(f"/commits/{new}/" in path for path in commit_paths)
            assert not remote.posts
        finally:
            channels.close()


def test_unapproved_and_expired_publications_make_no_remote_request(tmp_path: Path) -> None:
    head = _repository(tmp_path)
    with _remote(head) as (remote, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            now = time.time()
            channels.publication._clock = lambda: now
            channels.outbox._clock = lambda: now
            with pytest.raises(ChannelForbiddenError):
                channels.publication.prepare(_publication(principal="10"))
            draft = channels.publication.prepare(_publication(ttl_seconds=1))
            operation = draft["operation_id"]
            assert isinstance(operation, str) and draft["state"] == "prepared"
            assert channels.publication.prepare(_publication(ttl_seconds=300))["operation_id"] == operation
            assert not asyncio.run(channels.outbox.deliver_one())
            now += 2
            with pytest.raises(ChannelConflictError):
                channels.publication.approve(operation)
            assert not asyncio.run(channels.outbox.deliver_one()) and not remote.requests
        finally:
            channels.close()


@pytest.mark.parametrize("change", ("source", "remote", "instead_of", "head", "policy"))
def test_approved_publication_rechecks_its_live_authority_and_target(tmp_path: Path, change: str) -> None:
    head = _repository(tmp_path)
    with _remote(head) as (remote, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            operation = channels.publication.prepare(_publication())["operation_id"]
            assert isinstance(operation, str)
            assert channels.publication.approve(operation)["state"] == "queued"
            if change == "source":
                channels.revoke("github")
            elif change == "remote":
                _git(tmp_path, "remote", "set-url", "origin", "https://github.com/other/repository.git")
            elif change == "instead_of":
                _git(tmp_path, "config", "url.https://other.invalid/.insteadOf", "https://github.com/")
            elif change == "head":
                _git(tmp_path, "-c", "user.name=Test", "-c", "user.email=t@example.invalid",
                     "commit", "--allow-empty", "-m", "Unapproved successor")
            else:
                (tmp_path / ".praxis" / "permissions.json").write_text(
                    PermissionPolicy(tools=(ToolRule(pattern="read", decision="deny"),)).model_dump_json(),
                )
            asyncio.run(channels.outbox.deliver_one())
            assert channels.outbox.list()[0]["state"] == "revoked"
            assert remote.requests == []
        finally:
            channels.close()


def test_detached_host_reconciles_accepted_pr_after_sigkill_once(tmp_path: Path) -> None:
    head = _repository(tmp_path)
    with _remote(head) as (remote, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            draft = channels.publication.prepare(_publication())
            operation = draft["operation_id"]
            assert isinstance(operation, str)
            assert draft["target"]["head_sha"] == head
            assert channels.publication.approve(operation)["state"] == "queued"
            assert channels.publication.approve(operation)["state"] == "queued"
            remote.hold_ack = True
            with _host(tmp_path, port) as process:
                assert remote.accepted.wait(8)
                assert channels.outbox.list()[0]["state"] == "sending"
                process.kill()
                assert process.wait(timeout=5) == -signal.SIGKILL
            remote.release_ack.set()
            with _host(tmp_path, port):
                _wait(lambda: channels.outbox.list()[0]["state"] == "sent")
                assert channels.outbox.list()[0]["remote_id"] == "701"
                assert channels.publication.prepare(_publication())["state"] == "sent"
                assert channels.publication.approve(operation)["state"] == "sent"
            assert remote.posts == ["pulls"]
            assert remote.pulls[0]["head"]["sha"] == head
            assert remote.pulls[0]["base"]["ref"] == "main"
            assert remote.pulls[0]["body"] == f"Approved body\n\n<!-- praxis-delivery:{operation} -->"
            echo = _signed(channels, "pull_request", {
                "action": "opened", "sender": {"type": "User", "id": 10}, "pull_request": remote.pulls[0],
            })
            assert echo == {"status": "ignored_echo"}
        finally:
            channels.close()


def test_policy_changed_during_sending_commit_still_blocks_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = _repository(tmp_path)
    with _remote(head) as (remote, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            operation = channels.publication.prepare(_publication())["operation_id"]
            assert isinstance(operation, str)
            channels.publication.approve(operation)
            original = channels.outbox._authorize

            def barrier(row, *, dispatch: bool) -> None:
                if dispatch:
                    (tmp_path / ".praxis" / "permissions.json").write_text(
                        PermissionPolicy(tools=(ToolRule(pattern="open_pr", decision="deny"),)).model_dump_json(),
                    )
                original(row, dispatch=dispatch)
                if dispatch:
                    assert channels.outbox.list()[0]["state"] == "sending"

            monkeypatch.setattr(channels.outbox, "_authorize", barrier)
            assert asyncio.run(channels.outbox.deliver_one())
            assert channels.outbox.list()[0]["state"] == "revoked"
            assert remote.posts == []
        finally:
            channels.close()


def test_pr_ack_on_a_moved_remote_branch_stays_uncertain(tmp_path: Path) -> None:
    head = _repository(tmp_path)
    with _remote(head) as (remote, port):
        remote.bad_ack_sha = "c" * 40
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            operation = channels.publication.prepare(_publication())["operation_id"]
            assert isinstance(operation, str)
            channels.publication.approve(operation)
            assert asyncio.run(channels.outbox.deliver_one())
            assert channels.outbox.list()[0]["state"] == "uncertain"
            channels.outbox._clock = lambda: time.time() + 5
            assert asyncio.run(channels.outbox.reconcile_one())
            assert channels.outbox.list()[0]["state"] == "uncertain"
            assert not asyncio.run(channels.outbox.deliver_one())
            assert remote.posts == ["pulls"]
        finally:
            channels.close()


@pytest.mark.parametrize("comment_pull", (9, 10))
def test_review_reply_requires_exact_pr_and_comment_sha(tmp_path: Path, comment_pull: int) -> None:
    head = _repository(tmp_path)
    with _remote(head) as (remote, port):
        remote.comment_pull = comment_pull
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _register(channels)
            operation = channels.publication.prepare(_publication(
                kind="review_reply", base=None, title=None, comment_id=31,
            ))["operation_id"]
            assert isinstance(operation, str)
            channels.publication.approve(operation)
            assert asyncio.run(channels.outbox.deliver_one())
            if comment_pull == 9:
                assert remote.posts == ["pulls/9/comments/31/replies"]
                assert channels.outbox.list()[0]["remote_id"] == "702"
            else:
                assert remote.posts == [] and channels.outbox.list()[0]["state"] == "failed"
        finally:
            channels.close()


def test_native_git_push_transports_the_pinned_sha_to_the_exact_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    head = _repository(workspace)
    bare = tmp_path / "synthetic-origin.git"
    _git(tmp_path, "init", "--bare", str(bare))
    fake_git = workspace / ".venv" / "bin" / "git"
    fake_git.parent.mkdir(parents=True)
    fake_git.write_text("#!/bin/sh\nexit 23\n", encoding="utf-8")
    fake_git.chmod(0o700)
    git = GitPublication(child_env)
    original = git._git
    wire: list[tuple[str, ...]] = []

    async def isolated_git(cwd: Path, env: dict[str, str], *args: str) -> bool:
        if args[0] != "push":
            return await original(cwd, env, *args)
        wire.append(args)
        config = {
            env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"] for i in range(int(env["GIT_CONFIG_COUNT"]))
        }
        scheme, encoded = config["http.https://github.com/.extraHeader"].rsplit(" ", 1)
        assert scheme == "Authorization: Basic"
        assert b64decode(encoded).decode() == f"x-access-token:{_TOKEN}"
        assert all(encoded not in argument for argument in args)
        assert config["http.followRedirects"] == "false"
        assert _TOKEN not in repr(args)
        assert str(fake_git.parent) not in env["PATH"]
        # Rebind only the final test transport to a private file remote. The native Git
        # pack, non-force refspec, ownership gate, and durable sending commit are real.
        return await original(
            cwd, env, "-c", "protocol.file.allow=always", *args[:-2], str(bare), args[-1],
        )

    monkeypatch.setattr(git, "_git", isolated_git)
    with _remote(head) as (remote, port):
        provider = _loopback_provider(port)
        provider._git = git
        channels = open_channels(workspace, outbox_provider=provider)
        try:
            _register(channels)
            operation = channels.publication.prepare(_publication(
                kind="push", base=None, title=None, body=None,
            ))["operation_id"]
            assert isinstance(operation, str)
            channels.publication.approve(operation)
            assert asyncio.run(channels.outbox.deliver_one())
            assert channels.outbox.list()[0]["state"] == "sent"
            assert channels.outbox.list()[0]["remote_id"] == head
            assert _git(bare, "rev-parse", "refs/heads/feature") == head
            assert wire == [
                ("push", "--no-verify", "--", f"https://github.com/{_REPO}.git", f"{head}:refs/heads/feature"),
            ]
            assert remote.requests == [("GET", "/user")]
        finally:
            channels.close()


def test_native_git_push_stops_when_its_outbox_owner_is_killed(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    head = _repository(workspace)
    bare = tmp_path / "synthetic-origin.git"
    _git(tmp_path, "init", "--bare", str(bare))
    entered, release, scratch = (tmp_path / name for name in ("entered", "release", "scratch"))
    hook = bare / "hooks" / "pre-receive"
    hook.write_text(
        "#!/bin/sh\n"
        f"echo $$ > {shlex.quote(str(entered))}\n"
        f"while [ ! -e {shlex.quote(str(release))} ]; do /bin/sleep 0.02; done\n",
        encoding="utf-8",
    )
    hook.chmod(0o700)
    channels = open_channels(workspace)
    try:
        _register(channels)
        operation = channels.publication.prepare(_publication(kind="push", base=None, title=None, body=None))[
            "operation_id"
        ]
        assert isinstance(operation, str)
        channels.publication.approve(operation)
        code = """
import asyncio
import sys
from pathlib import Path

import httpx

from praxis.adapters.channels.git_publication import GitPublication
from praxis.adapters.channels.providers import ProviderClient
from praxis.interfaces.sdk import open_channels
from praxis.tools.builtins.child_env import child_env

workspace, remote, scratch = map(Path, sys.argv[1:])
git = GitPublication(child_env)
original = git._git

async def isolated_git(cwd, env, *args):
    if args[0] != "push":
        return await original(cwd, env, *args)
    scratch.write_text(env["HOME"])
    config_prefixes = ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
    local_env = {key: value for key, value in env.items() if not key.startswith(config_prefixes)}
    local_env.pop("GIT_CONFIG_COUNT")
    return await original(cwd, local_env, "-c", "protocol.file.allow=always", *args[:-2], str(remote), args[-1])

def transport(request):
    assert request.method == "GET" and request.url.path == "/user"
    return httpx.Response(200, json={"id": 10})

git._git = isolated_git
channels = open_channels(workspace, outbox_provider=ProviderClient(transport=httpx.MockTransport(transport), git=git))
try:
    asyncio.run(channels.outbox.deliver_one())
finally:
    channels.close()
"""
        with subprocess.Popen(
            [sys.executable, "-c", code, str(workspace), str(bare), str(scratch)],
        ) as owner:
            try:
                _wait(entered.exists)
                hook_pid = int(entered.read_text())
                assert channels.outbox.list()[0]["state"] == "sending"
                owner.kill()
                assert owner.wait(timeout=5) == -signal.SIGKILL

                def hook_exited() -> bool:
                    result = subprocess.run(["ps", "-p", str(hook_pid), "-o", "stat="], capture_output=True, text=True)
                    state = result.stdout.strip()
                    return not state or state.startswith("Z")

                _wait(hook_exited, timeout=3)
                _wait(lambda: not Path(scratch.read_text()).exists(), timeout=3)
                release.touch()
                assert not _git(bare, "for-each-ref", "--format=%(objectname)", "refs/heads/feature")
                channels.outbox.recover()
                assert channels.outbox.list()[0]["state"] == "uncertain"
                assert _git(workspace, "rev-parse", "HEAD") == head
            finally:
                release.touch()
                if owner.poll() is None:
                    owner.kill()
                    owner.wait(timeout=5)
    finally:
        channels.close()
