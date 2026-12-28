"""Native operator actions, with isolated local repositories and settings."""

import json
import subprocess
from types import SimpleNamespace

import pytest
from bridge import Bridge
from settings import add_mcp
from workspace_actions import allow_mcp_host, git_action, github_remote, mcp_auth, mcp_info, memory_action

from praxis.adapters.mcp.http_transport import _resolve_bearer
from praxis.interfaces.sdk import resolve_declared_policy


def test_git_index_commit_and_switch(tmp_path):
    root = tmp_path.resolve()

    def act(state, op, **args):
        return git_action(root, dict(op="git-" + op, revision=state.get("revision"), **args))

    state = act({}, "init")
    for key, value in (("user.email", "test@example.invalid"), ("user.name", "QA"), ("commit.gpgsign", "false")):
        subprocess.run(["git", "config", key, value], cwd=root, check=True)
    original = state["branch"]
    name = ":(glob)*"
    (root / name).write_text("one")
    (root / "-keep").write_text("two")
    with pytest.raises(ValueError, match="变化"):
        act(state, "stage", path=name)
    state = act({}, "status")
    state = act(state, "stage", path=name)
    assert [x["path"] for x in state["changes"] if x["staged"]] == [name]
    state = act(state, "unstage", path=name)
    assert not any(x["staged"] for x in state["changes"])
    state = act(state, "stage", path=name)
    state = act(state, "stage", path="-keep")
    state = act(state, "commit", message="native")
    assert not state["changes"] and state["history"][0].endswith(" native")
    state = act(state, "create", branch="codex/test")
    assert state["branch"] == "codex/test"
    state = act(state, "switch", branch=original)
    assert state["branch"] == original
    state = act(state, "link", slug="user/project")
    assert state["github"] == "https://github.com/user/project"
    with pytest.raises(ValueError):
        act(state, "link", slug="another/project")
    assert not github_remote("https://user:secret@github.com/u/p.git")
    assert not github_remote("https://github.com.evil.test/u/p.git")


def test_memory_version_and_edit(tmp_path):
    bridge = Bridge(None, 0)

    def run(op, **fields):
        return memory_action(bridge, tmp_path.resolve(), dict(op="memory-" + op, **fields))

    initial = run("status")
    data = run("add", key="native-test", text="record one", version=initial["version"])
    assert data["total_entries"] == 1
    with pytest.raises(ValueError, match="重新载入"):
        run("delete", key="native-test", version=initial["version"])
    data = run("edit", key="native-test", text="record two", version=data["version"])
    assert "record two" in json.dumps(data)
    assert "native-test" in json.dumps(run("explain", key="native-test"))
    data = run("configure", use_memories=True, generate_memories=False, version=data["version"])
    assert run("delete", key="native-test", version=data["version"])["total_entries"] == 0


def test_cli_bearer_is_scoped_to_one_endpoint(monkeypatch):
    monkeypatch.setattr("workspace_actions.gh_command", lambda *args: "scoped")
    monkeypatch.setattr("praxis.adapters.config.credentials.load_mcp_bearer", lambda *args: "default")
    cfg = SimpleNamespace(
        name="github", url="https://api.githubcopilot.com/mcp/", bearer_token_env_var=None, keychain=True
    )
    with mcp_auth({"github_cli": True}):
        assert _resolve_bearer(cfg) == "scoped"
        cfg.url += "?redirect"
        assert _resolve_bearer(cfg) == "default"
        cfg.url = cfg.url.split("?")[0]
        cfg.name = "other"
        assert _resolve_bearer(cfg) == "default"
    cfg.name = "github"
    assert _resolve_bearer(cfg) == "default"
    with pytest.raises(ValueError, match="官方"):
        add_mcp(None, dict(transport="http", auth="gh", name="github", url="https://example.org/mcp"))


def test_host_grant_is_exact_and_revision_checked(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    entry = dict(name="demo", url="https://mcp.example.org/mcp", enabled=True)
    monkeypatch.setattr("workspace_actions.mcp.configured_servers", lambda root: [entry])
    info = mcp_info(entry, resolve_declared_policy(root, None), root)
    req = dict(name="demo", host=info["host"], revision=info["revision"])
    with pytest.raises(ValueError):
        allow_mcp_host(root, {**req, "host": "example.org"})
    allow_mcp_host(root, req)
    policy = resolve_declared_policy(root, None)
    assert mcp_info(entry, policy, root)["network"] == "allow"
    assert mcp_info({"url": "https://example.org"}, policy, root)["network"] == "ask"
    with pytest.raises(ValueError):
        allow_mcp_host(root, req)
