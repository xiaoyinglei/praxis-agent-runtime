import asyncio
import json
from base64 import b64encode
from contextlib import closing

import pytest
from bridge import Bridge

from praxis.interfaces.sdk import ModelConfigStore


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
