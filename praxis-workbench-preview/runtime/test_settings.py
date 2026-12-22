import asyncio
import json
from base64 import b64encode
from contextlib import closing

import pytest
from bridge import Bridge

from praxis.interfaces.sdk import ConnectionEntry, ModelConfigStore
from praxis.protocol.items import ItemKind
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn


def test_workspace_usage_counts_recent_model_receipts_without_creating_a_database(tmp_path):
    bridge = Bridge(None)
    request = {"op": "workspace-usage", "workspace": str(tmp_path)}
    try:
        empty = asyncio.run(bridge.handle(request))
        assert empty["recorded_calls"] == 0
        folder = tmp_path / ".praxis"
        assert not folder.exists()
        folder.mkdir()
        with closing(Store(folder / "praxis.sqlite")) as store:
            for turn, model in [("normal", "local"), ("fixture", "scripted")]:
                create_turn(store, turn_id=turn, thread_id="usage", binding={"model": model})
            provider = {"input_tokens": 120, "output_tokens": 18, "source": "provider"}
            estimate = {"input_tokens": 40, "output_tokens": 9, "source": "estimated"}
            store.append_items("usage", "normal", [
                ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "fixture private content", "usage": provider}),
                ItemEntry(ItemKind.SUMMARY, {"usage": estimate}),
                ItemEntry(ItemKind.APPROVAL_REVIEW, {"phase": "started", "usage": provider}),
                ItemEntry(ItemKind.APPROVAL_REVIEW, {"phase": "finished", "model": "review"}),
                ItemEntry(ItemKind.MODEL_RESPONSE, {"usage": "unknown"}),
                ItemEntry(ItemKind.MODEL_RESPONSE, {"usage": provider, "old": True}),
            ])
            store.append_items("usage", "fixture", [ItemEntry(ItemKind.MODEL_RESPONSE, {"usage": provider})])
            store.transact(lambda conn: conn.execute(
                "UPDATE items SET created_at = 1 WHERE json_extract(payload, '$.old') = 1"
            ))
        assert asyncio.run(bridge.handle(request)) == {
            "days": 30, "input_tokens": 160, "output_tokens": 27,
            "recorded_calls": 2, "estimated_calls": 1, "unreported_calls": 2,
        }
    finally:
        bridge.temporary_config.cleanup()


def test_task_permissions_preserve_existing_rules_and_are_read_by_praxis(tmp_path):
    from praxis.interfaces.sdk import resolve_declared_policy
    from praxis.protocol.policy import network_decision, path_access, resolve_policy, tool_decision

    bridge = Bridge(None)
    request = {"workspace": str(tmp_path)}
    try:
        initial = asyncio.run(bridge.handle({**request, "op": "task-permissions"}))
        assert (initial["profile"], initial["network"], initial["search"]) == ("workspace", True, True)
        folder = tmp_path / ".praxis"
        folder.mkdir()
        (folder / "permissions.json").write_text(json.dumps({
            "network": {"denied_domains": ["restricted.example"]},
        }))
        current = asyncio.run(bridge.handle({**request, "op": "task-permissions"}))
        asyncio.run(bridge.handle({
            **request, "op": "task-permissions-save", "revision": current["revision"],
            "profile": "read-only", "network": False, "search": False,
        }))
        policy = resolve_declared_policy(tmp_path, None)
        resolved = resolve_policy(policy, tmp_path)
        assert not path_access(resolved, tmp_path / "draft.txt", write=True)
        assert network_decision(resolved, "https://example.org") == "deny"
        assert tool_decision(resolved, "web_search") == "deny"
        assert policy.network.denied_domains == ("restricted.example",)
        with pytest.raises(ValueError, match="配置已变化"):
            asyncio.run(bridge.handle({
                **request, "op": "task-permissions-save", "revision": current["revision"],
                "profile": "workspace", "network": True, "search": True,
            }))
    finally:
        bridge.temporary_config.cleanup()


def test_desktop_model_persists_in_shared_store(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path / "config"))
    bridge = Bridge(None)
    request = dict(
        op="model-save", provider="ollama", model="local-coder", base_url="http://127.0.0.1:11434", default=True
    )
    result = asyncio.run(bridge.handle(request))
    assert result["id"] == "local-coder"
    with closing(ModelConfigStore()) as store:
        assert store.default_model() == "local-coder"
        assert store.resolve_spec(None).wire_model_id == "local-coder"


def test_task_model_token_defaults_are_persisted_for_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path / "config"))
    bridge = Bridge(None)
    try:
        asyncio.run(bridge.handle({
            "op": "model-save", "provider": "ollama", "model": "local-coder",
            "base_url": "http://127.0.0.1:11434", "default": True,
        }))
        update = {"op": "model-task-save", "model": "local-coder", "context_tokens": 18000, "compact_tokens": 12000}
        asyncio.run(bridge.handle(update))
        with closing(ModelConfigStore()) as store:
            spec = store.resolve_spec(None)
            assert (spec.context_window_tokens, spec.auto_compact_token_limit) == (18000, 12000)
        with pytest.raises(ValueError, match="不支持"):
            asyncio.run(bridge.handle({**update, "speed": "priority"}))
        with pytest.raises(ValueError, match="预留"):
            asyncio.run(bridge.handle({**update, "compact_tokens": 18000}))
        asyncio.run(bridge.handle({**update, "compact_tokens": None}))
        with closing(ModelConfigStore()) as store:
            assert store.resolve_spec(None).auto_compact_token_limit is None
    finally:
        bridge.temporary_config.cleanup()


@pytest.mark.parametrize("op", ["search-save", "search-import"])
def test_search_refuses_to_persist_a_provider_overridden_by_the_environment(tmp_path, monkeypatch, op):
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("PRAXIS_WEB_SEARCH_PROVIDER", "brave")
    data = {"version": 1, "provider": "deepseek"}
    if op == "search-import":
        data["key_file"] = str(tmp_path / "deepseek.key")
    else:
        data["api_key_env"] = "DEEPSEEK_SEARCH_KEY"
    config = tmp_path / "web.json"
    config.write_text(json.dumps(data))
    original = config.read_bytes()
    attempts = []
    monkeypatch.setattr("settings.save_web_search_credential", lambda *args: attempts.append("save"))
    monkeypatch.setattr("settings.read_legacy_web_search_credential", lambda *_: attempts.append("import") or "fixture")
    monkeypatch.setattr("settings.resolve_web_search_credential", lambda *_: None)

    bridge = Bridge(None)
    try:
        request = {"op": op, "provider": "deepseek"}
        if op == "search-save":
            request["credential"] = "fixture"
        with pytest.raises(ValueError, match="PRAXIS_WEB_SEARCH_PROVIDER"):
            asyncio.run(bridge.handle(request))
        assert attempts == []
        assert config.read_bytes() == original
        assert not list(tmp_path.glob("web.json.legacy-*"))
    finally:
        bridge.temporary_config.cleanup()


def test_search_status_identifies_the_effective_provider_and_source(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("PRAXIS_WEB_SEARCH_PROVIDER", "brave")
    (tmp_path / "web.json").write_text('{"version":1,"provider":"tavily","api_key_env":"SEARCH_KEY"}')

    def resolve(name, endpoint):
        assert name == "SEARCH_KEY"
        return "fixture" if endpoint == "https://api.search.brave.com/res/v1/web/search" else None

    monkeypatch.setattr("settings.resolve_web_search_credential", resolve)
    bridge = Bridge(None)
    try:
        status = asyncio.run(bridge.handle({"op": "search-status"}))
        assert status["configured"] and status["has_credential"]
        assert status["provider"] == "brave"
        assert status["provider_source"] == "PRAXIS_WEB_SEARCH_PROVIDER"
        assert status["configured_provider"] == "tavily"
        monkeypatch.delenv("PRAXIS_WEB_SEARCH_PROVIDER")
        status = asyncio.run(bridge.handle({"op": "search-status"}))
        assert status["provider"] == "tavily" and status["provider_source"] == "web.json"
        assert not status["has_credential"]

        monkeypatch.setenv("PRAXIS_WEB_SEARCH_PROVIDER", "brave")
        (tmp_path / "web.json").write_text('{"version":1,"api_key_env":"SEARCH_KEY"}')
        status = asyncio.run(bridge.handle({"op": "search-status"}))
        assert status["configured"] and status["has_credential"]
        assert status["configured_provider"] is None and status["provider"] == "brave"
    finally:
        bridge.temporary_config.cleanup()


def test_desktop_search_setup_saves_through_praxis_and_tests_only_the_selected_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("PRAXIS_WEB_SEARCH_PROVIDER", raising=False)
    secrets = {}
    monkeypatch.setattr("settings.resolve_web_search_credential", lambda name, endpoint: secrets.get((name, endpoint)))
    monkeypatch.setattr("settings.save_web_search_credential",
                        lambda name, endpoint, value: secrets.update({(name, endpoint): value}))
    config = tmp_path / "web.json"
    config.write_text('{"version":1,"limits":{"turn_requests":12},"browser":{"browser_requests":4}}')

    async def fake_search(client, connection, key, query, count):
        assert connection.provider == "tavily"
        assert key == "local-search-fixture"
        assert query == "IANA example.com reserved domains" and count == 2
        client._authorize("https://api.tavily.com/search")
        with pytest.raises(ValueError, match="只能访问"):
            client._authorize("https://search.example.invalid/")
        return [{}]

    monkeypatch.setattr("settings.run_web_search", fake_search)

    async def run():
        bridge = Bridge(None)
        first = await bridge.handle({"op": "search-status"})
        assert not first["configured"] and not first["has_credential"]
        saved = await bridge.handle({
            "op": "search-save", "provider": "tavily", "credential": "local-search-fixture",
        })
        assert saved["configured"] and saved["has_credential"] and saved["provider"] == "tavily"
        after_reopen = await Bridge(None).handle({"op": "search-status"})
        assert after_reopen == saved
        tested = await bridge.handle({"op": "search-check", "provider": "tavily"})
        assert tested == {"ok": True, "count": 1}
        persisted = config.read_text()
        assert "local-search-fixture" not in persisted and "local-search-fixture" not in str(saved)
        assert json.loads(persisted)["limits"] == {"turn_requests": 12}
        assert json.loads(persisted)["browser"] == {"browser_requests": 4}

    asyncio.run(run())


def test_desktop_imports_legacy_search_key_without_exposing_or_removing_it(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("PRAXIS_WEB_SEARCH_PROVIDER", raising=False)
    key_file = tmp_path / "deepseek.key"
    key_file.write_text("old-search-fixture")
    key_file.chmod(0o600)
    config = tmp_path / "web.json"
    original = {"version": 1, "provider": "deepseek", "key_file": str(key_file)}
    config.write_text(json.dumps(original))
    found = {}
    monkeypatch.setattr("settings.save_web_search_credential",
                        lambda name, endpoint, value: found.update({(name, endpoint): value}))
    monkeypatch.setattr("settings.resolve_web_search_credential", lambda name, endpoint: found.get((name, endpoint)))

    async def run():
        bridge = Bridge(None)
        before = await bridge.handle({"op": "search-status"})
        assert before["legacy"] == "deepseek"
        assert not found
        saved = await bridge.handle({"op": "search-import", "provider": "deepseek"})
        assert saved["configured"] and saved["has_credential"] and saved["legacy"] is None
        assert "old-search-fixture" not in str(saved)
        assert json.loads(config.read_text()) == {
            "version": 1, "provider": "deepseek", "api_key_env": "DEEPSEEK_SEARCH_KEY",
        }
        backup, = tuple(tmp_path.glob("web.json.legacy-*"))
        assert json.loads(backup.read_text()) == original
        assert key_file.is_file()

    asyncio.run(run())


def test_desktop_distinguishes_flash_switch_from_missing_credential(monkeypatch):
    def missing(*args, **kwargs):
        assert kwargs["require_direct"]
        raise ValueError("credential fixture is missing")

    async def run():
        bridge = Bridge(None)
        monkeypatch.setattr(bridge, "select_model", missing)
        off = await bridge.handle({"op": "approval-review-status", "review_model": ""})
        assert off == {"enabled": False, "has_credential": False}
        unavailable = await bridge.handle({"op": "approval-review-status", "review_model": "deepseek-flash"})
        assert unavailable == {"enabled": True, "has_credential": False}
        monkeypatch.setattr(bridge, "select_model", lambda *args, **kwargs: (None, "review-fixture"))
        ready = await bridge.handle({"op": "approval-review-status", "review_model": "deepseek-flash"})
        assert ready == {"enabled": True, "has_credential": True}

    asyncio.run(run())


def test_desktop_rejects_home_as_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ValueError, match="选择项目文件夹"):
        asyncio.run(Bridge(None).handle(dict(op="workspace", workspace=str(tmp_path))))
    assert not (tmp_path / ".praxis").exists()


def test_add_existing_skill_directory_is_shared_and_removing_leaves_the_files(monkeypatch, tmp_path):
    from praxis.interfaces.sdk import load_skill_catalog

    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("SKILL_PATH", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    personal = tmp_path / "personal"
    personal.mkdir()
    manifest = personal / "SKILL.md"
    manifest.write_text("---\nname: personal\ndescription: A personal Skill\n---\n\nKeep the files.\n")

    async def run():
        bridge = Bridge(None)
        await bridge.handle({"op": "skill-source-add", "path": str(personal)})
        result = await Bridge(None).handle({"op": "skill-sources", "workspace": str(project)})
        assert result["sources"] == [{"path": str(personal.resolve()), "available": True}]
        assert load_skill_catalog(project).get("personal") is not None
        await bridge.handle({"op": "skill-source-remove", "path": str(personal)})
        assert load_skill_catalog(project).get("personal") is None
        assert manifest.is_file()

    asyncio.run(run())


def test_selected_skill_and_attachment_are_durable_before_submit(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path / "config"))
    workspace = tmp_path / "project"
    skill = workspace / ".agents" / "skills" / "fixture"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: fixture\ndescription: A real skill\n---\n\nProof.\n")
    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps([{"content": "done"}]))

    async def run():
        bridge = Bridge(responses)
        req = dict(workspace=str(workspace), thread="attachments", mode="on-request")
        rows = await bridge.handle(dict(req, op="skills"))
        assert any(row["name"] == "fixture" and row["enabled"] for row in rows)
        selected = await bridge.handle(dict(req, op="draft", revision=0, text="", skill="fixture"))
        draft = await bridge.handle(dict(req, op="draft", revision=selected["revision"], text="原任务\n第二行"))
        assert draft["skill"] == "fixture"
        attached = await bridge.handle(
            dict(
                req,
                op="attach",
                revision=draft["revision"],
                text=draft["text"],
                name="proof.txt",
                data=b64encode(b"attachment marker").decode(),
            )
        )
        assert attached["skill"] == "fixture"
        await bridge.handle(dict(req, op="submit", text=draft["text"], revision=attached["revision"]))
        await asyncio.gather(*bridge.tasks.values())
        view = await bridge.handle(dict(req, op="view"))
        message = next(item["payload"] for item in view["items"] if item["kind"] == "user_message")
        assert message["text"] == "原任务\n第二行"
        assert message["selected_skill"] == "fixture"
        assert message["attachments"][0]["name"] == "proof.txt"
        assert any(
            record["payload"].get("tool_name") == "invoke_skill" and record["payload"].get("status") == "ok"
            for record in view["review"]
        )

    asyncio.run(run())


def test_desktop_cannot_retarget_an_existing_connection(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path / "config"))
    connection = ConnectionEntry("desktop-coder", "ollama", "http://127.0.0.1:11434")
    with closing(ModelConfigStore()) as store:
        store.upsert_connection(connection)
        before = store.revision
    bridge = Bridge(None)
    try:
        with pytest.raises(ValueError, match="其他端点"):
            asyncio.run(bridge.handle({
                "op": "model-save", "provider": "ollama", "model": "coder",
                "base_url": "http://127.0.0.1:11555", "default": True,
            }))
        with closing(ModelConfigStore()) as store:
            assert store.revision == before
            assert store.get_connection(connection.name) == connection
            assert store.get("coder") is None
            assert store.default_model() is None
    finally:
        bridge.temporary_config.cleanup()
