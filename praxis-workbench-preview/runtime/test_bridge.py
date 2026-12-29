"""Exercise the shipping stdio boundary with a real SDK, store, and tool."""

import asyncio
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pymupdf
import pytest
from docx import Document
from openpyxl import Workbook

from praxis.adapters.sandbox.base import probe_backend
from praxis.core.context import to_messages
from praxis.interfaces.sdk import WorkspaceAccess, open_session_controls


@pytest.mark.parametrize("op", ["resume", "decide", "mode"])
@pytest.mark.parametrize(
    ("initial_review", "next_review"),
    [("deepseek-flash", ""), ("", "deepseek-flash")],
)
def test_paused_session_is_reopened_for_changed_review_model(tmp_path, monkeypatch, op, initial_review, next_review):
    from bridge import Bridge

    async def exercise():
        bridge = Bridge(None)
        first = Mock(status_seq=Mock(return_value=7), aclose=AsyncMock())
        reopened = Mock(status_seq=Mock(return_value=7), aclose=AsyncMock())
        bundle = Mock(statuses=(), aclose=AsyncMock())
        reconnected = Mock(statuses=(), aclose=AsyncMock())
        first.aclose.side_effect = bundle.aclose
        reopened.aclose.side_effect = reconnected.aclose
        connect = AsyncMock(side_effect=[bundle, reconnected])
        open_model = Mock(side_effect=[first, reopened])
        monkeypatch.setattr("bridge.resolve_mcp_config_path", lambda _: tmp_path / "mcp.yaml")
        monkeypatch.setattr("bridge.resolve_declared_policy", lambda *_: None)
        monkeypatch.setattr("bridge.connect_mcp_servers", connect)
        monkeypatch.setattr(bridge, "model_session", open_model)
        monkeypatch.setattr("bridge.send", Mock())
        observe = AsyncMock(side_effect=[
            SimpleNamespace(status="paused", turn_id="original-turn"),
            SimpleNamespace(status="paused", turn_id="original-turn"),
            SimpleNamespace(status="completed", turn_id="original-turn"),
        ])
        monkeypatch.setattr(bridge, "observe", observe)
        request = {"pause": 7, "request": 3, "verdict": "deny", "review_model": initial_review}
        try:
            await bridge.drive("resume", request, tmp_path, "thread", "on-request", "original-turn")
            await bridge.drive("resume", request, tmp_path, "thread", "on-request", "original-turn")
            open_model.assert_called_once()
            first.aclose.assert_not_awaited()

            request.update(review_model=next_review)
            await bridge.drive(op, request, tmp_path, "thread", "on-request", "original-turn")
            assert open_model.call_count == 2
            assert open_model.call_args.args[3] == "original-turn"
            assert open_model.call_args.kwargs == {
                "bundle": reconnected, "review_model": next_review, "access": WorkspaceAccess(), "enable_memory": False,
            }
            assert [call.args[1] for call in observe.await_args_list] == [first, first, reopened]
            first.aclose.assert_awaited_once()
            bundle.aclose.assert_awaited_once()
            assert not bridge.paused_sessions
        finally:
            bridge.temporary_config.cleanup()

    asyncio.run(exercise())


@pytest.mark.parametrize(("before", "after"), [("bypass", "ask"), ("ask", "bypass"), ("ask", "on-request")])
def test_paused_session_rebinds_tools_when_desktop_read_scope_changes(tmp_path, monkeypatch, before, after):
    from bridge import Bridge

    from praxis import Limits, SessionOptions, open_session

    script = tmp_path / "answer.json"
    script.write_text('[{"content":"unused"}]')
    bridge = Bridge(script)
    selected = str(tmp_path / "selected")
    request = {"desktop_approval": True, "external_read_dirs": [selected], "review_model": ""}
    events = []
    seen = []
    monkeypatch.setattr("bridge.send", events.append)

    async def exercise():
        async with open_session(tmp_path, scripted=script, options=SessionOptions(budget=Limits(steps=0))) as initial:
            paused = await initial.submit("inspect")

        async def observe(operation, session, root, thread):
            seen.append((session, session.permissions.external_read_dirs))
            return paused if len(seen) == 1 else SimpleNamespace(status="completed")

        monkeypatch.setattr(bridge, "observe", observe)
        try:
            for mode in (before, after):
                await bridge.drive("resume", request, tmp_path, "default", mode, paused.turn_id)
            assert not any(event["event"] == "operation_error" for event in events), events
            expected = [("/",) if mode == "bypass" else (selected,) for mode in (before, after)]
            assert [dirs for _, dirs in seen] == expected
            assert (seen[0][0] is seen[1][0]) == ("bypass" not in (before, after))
        finally:
            for cached in bridge.paused_sessions.values():
                await cached.session.aclose()
            bridge.temporary_config.cleanup()

    asyncio.run(exercise())


def test_pricing_pause_uses_the_sdk_retry_and_reopens_to_reload_costs(tmp_path, monkeypatch):
    from bridge import Bridge

    from praxis import Limits, ResumeAction, SessionOptions, open_session

    script = tmp_path / "answer.json"
    script.write_text('[{"content":"not sent without a price"}]')
    bridge = Bridge(script)
    events = []
    monkeypatch.setattr("bridge.send", events.append)

    async def exercise():
        options = SessionOptions(budget=Limits(cost_micros=10))
        async with open_session(tmp_path, scripted=script, options=options) as session:
            paused = await session.submit("inspect")
            assert paused.resume_actions == (ResumeAction.RETRY,)
            view = bridge.turn_view(session, session.status(paused.turn_id))
            assert view["can_resume"] and view["reason"] == "pricing_unavailable"
            assert not view["resolutions"] and not view["unknown"]
        request = {"pause": view["status_seq"], "review_model": ""}
        await bridge.drive("resume", request, tmp_path, "default", "on-request", paused.turn_id)
        assert not any(event["event"] == "operation_error" for event in events), events
        assert not bridge.paused_sessions
        with bridge.controls(tmp_path, "default") as controls:
            assert controls.result(paused.turn_id) == paused
            assert not any(item.kind == "model_budget_dispatch" for item in controls.items())

    asyncio.run(exercise())


class BridgeTest(unittest.TestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory(prefix="praxis-workbench-")
        self.addCleanup(storage.cleanup)
        self.base = Path(storage.name)
        self.workspace = self.base / "workspace"
        self.workspace.mkdir()
        for args in [
            ("init", "-q"),
            (
                "-c",
                "user.name=Acceptance",
                "-c",
                "user.email=qa@example.test",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "base",
            ),
        ]:
            subprocess.run(["/usr/bin/git", "-C", self.workspace, *args], check=True)
        self.script = self.base / "responses.json"
        self.script.write_text(
            json.dumps(
                [
                    {
                        "content": "先记录计划，然后写入报告。",
                        "reasoning": "fixture-hidden-reasoning-marker",
                        "tool_calls": [
                            {
                                "type": "tool_call", "call_id": "plan",
                                "name": "update_plan",
                                "input": {"plan": [{"step": "写报告", "status": "in_progress"}]},
                            }
                        ],
                    },
                    {
                        "content": "等待写入审批。",
                        "tool_calls": [
                            {
                                "type": "tool_call", "call_id": "write",
                                "name": "write",
                                "input": {"path": "report.txt", "content": "accepted\n"},
                            }
                        ],
                        "usage": {"input_tokens": 97, "output_tokens": 22, "cached_input_tokens": 12},
                    },
                    {"content": "报告已经写入。", "usage": {"input_tokens": 112, "output_tokens": 6}},
                ]
            ),
            encoding="utf-8",
        )
        self.request_id = 0
        self.launch()

    def launch(self):
        env = os.environ | {
            "PRAXIS_CONFIG_DIR": str(self.base / "config"),
            "PRAXIS_STATE_DIR": str(self.base / "state"),
        }
        entry = Path(__file__).with_name("bridge.py")
        self.child = subprocess.Popen(
            [sys.executable, "-u", entry, "--scripted", self.script, "--scripted-delay", "0.25"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self.addCleanup(self.close)
        child = self.child
        incoming = self.incoming = queue.Queue()
        self.notifications = []
        threading.Thread(target=lambda: [incoming.put(line) for line in child.stdout], daemon=True).start()

    def close(self):
        if self.child.poll() is None:
            self.child.stdin.close()
            self.child.wait(timeout=10)
        self.child.stdout.close()
        self.child.stderr.close()

    def request(self, op, **data):
        self.request_id += 1
        req = {"id": self.request_id, "op": op, "workspace": str(self.workspace), **data}
        self.assertTrue(os.path.exists(Path(__file__).with_name("bridge.py")), "missing workbench bridge")
        self.child.stdin.write(json.dumps(req) + "\n")
        self.child.stdin.flush()
        while True:
            response = json.loads(self.incoming.get(timeout=10))
            if response.get("id") == self.request_id:
                return response
            self.notifications.append(response)

    def ok(self, op, **data):
        response = self.request(op, **data)
        self.assertNotIn("error", response)
        return response["result"]

    def wait_for(self, status, thread="test-thread"):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            view = self.ok("view", thread=thread)
            if view["turn"] and view["turn"]["status"] == status and not view["busy"]:
                return view
            time.sleep(0.08)
        self.fail(f"did not reach {status}: {view}")

    def test_approval_survives_relaunch_and_is_bound_to_the_original_request(self):
        thread = "test-thread"
        self.assertEqual(self.ok("workspace")["threads"], [])
        self.ok("submit", thread=thread, text="写报告", mode="ask", revision=0)
        waiting = self.wait_for("paused")
        request = waiting["turn"]["pending"][0]
        turn = waiting["turn"]["id"]
        pause = waiting["turn"]["status_seq"]
        self.assertTrue(any(n["event"] == "stream" and n["phase"] == "text" for n in self.notifications))
        self.assertFalse((self.workspace / "report.txt").exists())
        self.assertEqual(waiting["plan"]["steps"][0]["step"], "写报告")
        self.close()
        self.launch()
        reopened = self.wait_for("paused")
        self.assertEqual(reopened["turn"]["pending"], [request])
        stale = self.request(
            "decide", thread=thread, turn=turn, request=request["seq"], pause=pause - 1, verdict="allow"
        )
        self.assertIn("error", stale)
        self.assertFalse((self.workspace / "report.txt").exists())
        self.ok("decide", thread=thread, turn=turn, request=request["seq"], pause=pause, verdict="allow")
        completed = self.wait_for("completed")
        self.assertTrue(
            (self.workspace / "report.txt").exists(),
            [
                (
                    item["payload"].get("name"),
                    item["payload"].get("status"),
                    item["payload"].get("error", {}).get("code"),
                )
                for item in completed["items"]
                if item["kind"] == "tool_result"
            ],
        )
        self.assertEqual((self.workspace / "report.txt").read_text(), "accepted\n")
        self.assertTrue(any(i["kind"] == "approval_decision" for i in completed["items"]))
        self.assertTrue(
            any(
                i["kind"] == "model_response" and i["payload"]["usage"]["cached_input_tokens"] == 12
                for i in completed["items"]
            )
        )
        self.assertIn("+accepted", self.ok("diff", thread=thread)["files"][0]["patch"])
        older = self.ok("view", thread=thread, before=completed["items"][3]["seq"], limit=2)
        self.assertEqual(len(older["items"]), 2)
        self.assertTrue(all(i["seq"] < completed["items"][3]["seq"] for i in older["items"]))
        anchor = completed["items"][6]["seq"]
        reopened_window = self.ok("view", thread=thread, around=anchor, limit=2)
        self.assertEqual(reopened_window["items"][2]["seq"], anchor)
        self.assertTrue(reopened_window["has_more"])
        config = self.workspace / ".praxis" / "delivery_checks.json"
        config.write_text(json.dumps({"checks": {"report": {"command": "grep -qx accepted report.txt"}}}))
        self.ok("verify", thread=thread, turn=turn, check="report")
        if not probe_backend().available:
            failed = self.wait_for("failed")
            self.assertNotEqual(failed["turn"]["id"], turn)
            self.assertFalse(failed["turn"]["pending"])
            denied, = (
                item["payload"] for item in failed["review"]
                if item["kind"] == "tool_result" and item["payload"]["name"] == "verify_changes"
            )
            self.assertEqual(
                (denied["status"], denied["error"]["code"], denied["error"]["message"]),
                ("denied", "permission_denied", "sandbox_unavailable"),
            )
            return
        verifying = self.wait_for("paused")
        verification_turn = verifying["turn"]
        self.assertNotEqual(verification_turn["id"], turn)
        self.ok(
            "decide",
            thread=thread,
            turn=verification_turn["id"],
            request=verification_turn["pending"][0]["seq"],
            pause=verification_turn["status_seq"],
            verdict="allow",
        )
        result = self.wait_for("completed")
        check = next(
            item["payload"]
            for item in result["review"]
            if item["kind"] == "tool_result" and item["payload"]["name"] == "verify_changes"
        )
        self.assertEqual(check["evidence"]["exit_code"], 0)
        self.assertEqual(check["evidence"]["source_turn_id"], turn)

    def test_turn_review_excludes_existing_edits_and_verifies_the_pinned_snapshot(self):
        thread = "test-thread"
        script = json.loads(self.script.read_text())
        script[0]["tool_calls"].append({
            "type": "tool_call", "call_id": "read-report", "name": "read", "input": {"path": "report.txt"},
        })
        script[1]["tool_calls"][0]["input"]["content"] = "my existing edit\naccepted\n"
        script[-1]["content"] = "## Changes\n\n- Report updated\n\n<script>alert(1)</script>"
        self.script.write_text(json.dumps(script))
        self.close()
        self.launch()
        report = self.workspace / "report.txt"
        report.write_text("original\nbefore\n")
        subprocess.run(["/usr/bin/git", "-C", self.workspace, "add", "report.txt"], check=True)
        subprocess.run([
            "/usr/bin/git", "-C", self.workspace, "-c", "user.name=Acceptance", "-c", "user.email=qa@example.test",
            "-c", "commit.gpgsign=false", "commit", "-qm", "track report",
        ], check=True)
        report.write_text("my existing edit\nbefore\n")
        (self.workspace / "scratch.txt").write_text("unrelated edit\n")

        self.ok("submit", thread=thread, text="写报告", mode="ask", revision=0)
        waiting = self.wait_for("paused")
        turn = waiting["turn"]["id"]
        self.ok(
            "decide", thread=thread, turn=turn, request=waiting["turn"]["pending"][0]["seq"],
            pause=waiting["turn"]["status_seq"], verdict="allow",
        )
        completed = self.wait_for("completed")
        self.assertEqual(report.read_text(), "my existing edit\naccepted\n", completed["review"])
        message = next(
            item["payload"] for item in reversed(completed["items"]) if item["kind"] == "model_response"
        )
        self.assertNotIn("content_html", message)
        heading, bullet, literal = message["blocks"]
        self.assertEqual((heading["heading"], heading["text"]), (2, "Changes"))
        self.assertEqual((bullet["marker"], bullet["text"]), ("• ", "Report updated"))
        self.assertEqual((literal["kind"], literal["text"]), ("text", "<script>alert(1)</script>"))
        review = self.ok("turn_diff", thread=thread, turn=turn)
        self.assertEqual([file["path"] for file in review["files"]], ["report.txt"])
        patch = review["files"][0]["patch"]
        self.assertIn("\n my existing edit\n-before\n+accepted\n", patch)
        self.assertNotIn("+my existing edit", patch)
        worktree = {file["path"]: file["patch"] for file in self.ok("diff", thread=thread)["files"]}
        self.assertIn("+my existing edit", worktree["report.txt"])
        self.assertIn("scratch.txt", worktree)
        self.assertFalse(review["checks"])

        report.write_text("later edit\n")
        config = self.workspace / ".praxis" / "delivery_checks.json"
        config.write_text(json.dumps({"checks": {"report": {"command": "grep -x accepted report.txt"}}}))
        self.close()
        self.launch()
        reopened = self.ok("turn_diff", thread=thread, turn=turn)
        self.assertEqual(reopened["snapshot"], review["snapshot"])
        self.assertEqual(reopened["files"], review["files"])
        self.assertEqual(reopened["configured_checks"], ["report"])
        self.assertIn("error", self.request("verify", thread=thread, turn=turn, check="report", checkpoint="0" * 40))
        self.ok("verify", thread=thread, turn=turn, check="report", checkpoint=review["snapshot"])
        if not probe_backend().available:
            self.wait_for("failed")
        else:
            waiting = self.wait_for("paused")
            verifying = waiting["turn"]
            self.assertEqual(verifying["verification"], "pending")
            self.assertEqual(verifying["verification_checks"], ["report"])
            self.assertEqual(waiting["review_turn"], turn)
            approval = next(item for item in waiting["items"] if item["seq"] == verifying["pending"][0]["seq"])
            self.assertEqual(approval["payload"]["command_preview"], "grep -x accepted report.txt")
            self.ok(
                "decide", thread=thread, turn=verifying["id"], request=verifying["pending"][0]["seq"],
                pause=verifying["status_seq"], verdict="allow",
            )
            checked = self.wait_for("completed")["turn"]
            self.assertEqual(checked["verification"], "passed")
            self.assertEqual(checked["verification_version"], review["snapshot"])
            self.assertEqual(len(checked["verification_proof_ids"]), 1)
        checked_review = self.ok("turn_diff", thread=thread, turn=turn)
        check, = checked_review["checks"]
        if probe_backend().available:
            self.assertEqual(check["verification"], "passed")
            self.assertIs(checked_review["workspace_matches_verification"], False)
            self.assertEqual(check["payload"]["evidence"]["version"], review["snapshot"])
            self.assertEqual(check["payload"]["evidence"]["exit_code"], 0)
            self.assertIn("accepted", self.ok("artifact", thread=thread, seq=check["seq"])["text"])
        else:
            self.assertEqual(check["payload"]["error"]["message"], "sandbox_unavailable")
        self.assertEqual(report.read_text(), "later edit\n")

    def test_model_stream_exposes_progress_and_usage_without_private_text(self):
        thread = "telemetry"
        self.ok("submit", thread=thread, text="运行用量检查", mode="on-request", revision=0)
        completed = self.wait_for("completed", thread)
        notices = [item for item in self.notifications if item.get("event") == "stream"]
        started = [item for item in notices if item["phase"] == "start"]
        self.assertTrue(started and started[0]["usage"]["input_tokens"] > 0)
        self.assertEqual(started[0]["usage"]["source"], "estimated")
        self.assertTrue(
            any(
                item["phase"] == "progress"
                and item["activity"] == "reasoning"
                and item["usage"]["output_tokens"] > 0
                for item in notices
            )
        )
        final = [item for item in notices if item["phase"] == "commit"]
        self.assertEqual(final[-1]["usage"]["output_tokens"], 6)
        actions = [item["payload"] for item in completed["review"] if item["kind"] == "model_response"]
        self.assertTrue(actions[0]["reasoning_present"])
        self.assertEqual(actions[0]["tool_call_count"], 1)
        self.assertEqual(actions[1]["usage"]["cached_input_tokens"], 12)
        self.assertGreater(completed["turn"]["finished_at"], completed["turn"]["started_at"])
        self.assertNotIn("fixture-hidden-reasoning-marker", json.dumps([completed, notices]))

    def test_completed_turn_keeps_draft_cursor_across_relaunch(self):
        thread = "follow-up"
        first = self.ok("draft", thread=thread, text="第一轮", revision=0)
        self.ok("submit", thread=thread, text="第一轮", mode="on-request", revision=first["revision"])
        completed = self.wait_for("completed", thread)
        consumed = completed["draft"]
        self.assertFalse(consumed["editable"])
        self.assertEqual(consumed["turn"], completed["turn"]["id"])
        cursor = completed["draft_revision"]
        self.assertEqual(cursor, consumed["revision"])
        self.close()
        self.launch()
        resumed = self.ok("view", thread=thread)
        self.assertEqual(resumed["draft_revision"], cursor)
        follow_up = self.ok("draft", thread=thread, text="重开后发送第二轮", revision=cursor)
        self.ok("submit", thread=thread, mode="on-request", text=follow_up["text"], revision=follow_up["revision"])
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            second = self.ok("view", thread=thread)
            if second["turn"]["id"] != completed["turn"]["id"] and not second["busy"]:
                messages = [item["payload"]["text"] for item in second["items"] if item["kind"] == "user_message"]
                self.assertEqual(messages, ["第一轮", "重开后发送第二轮"])
                return
            time.sleep(0.08)
        self.fail("second user message was never submitted")

    def test_workbook_and_recognized_image_reach_the_model_as_one_attachment_batch(self):
        self.close()
        self.script.write_text(json.dumps([{"content": "已收到附件。"}]))
        self.launch()
        workbook = Workbook()
        workbook.active.title = "新品统计"
        workbook.active.append(["名称", "数量"])
        workbook.active.append(["龙牌家装", 42])
        workbook.create_sheet("明细").append(["规格", "高端款"])
        output = BytesIO()
        workbook.save(output)
        workbook.close()
        document = Document()
        document.add_paragraph("合同正文测试")
        word = BytesIO()
        document.save(word)
        with pymupdf.open() as document:
            document.new_page().insert_text((36, 36), "PDF fixture 128")
            pdf = document.tobytes()
        files = [
            {"name": "龙牌高端家装、新品数据统计表.xlsx", "data": b64encode(output.getvalue()).decode()},
            {"name": "截图.png", "kind": "image-text", "data": b64encode("图片文字\n订单 123".encode()).decode()},
            {"name": "合同.docx", "data": b64encode(word.getvalue()).decode()},
            {"name": "说明.pdf", "data": b64encode(pdf).decode()},
        ]
        batch = self.ok("attach", thread="test-thread", revision=0, text="", files=files)
        self.assertEqual([ref["name"] for ref in batch["attachments"]], [file["name"] for file in files])
        bad = {"name": "bad.xlsx", "data": b64encode(b"invalid archive").decode()}
        self.assertIn("error", self.request(
            "attach", thread="test-thread", revision=batch["revision"], text="", files=[bad],
        ))
        self.ok("submit", thread="test-thread", revision=batch["revision"], text="")
        turn = self.wait_for("completed")["turn"]["id"]
        session = open_session_controls(self.workspace.resolve(), thread_id="test-thread", read_only=True)
        try:
            messages = to_messages(session.store.read_turn_items(turn), attachment_content=session.attachment_content)
        finally:
            session.close()
        content = next(message.content for message in messages if message.role == "user")
        for text in ("新品统计", "龙牌家装\t42", "明细", "高端款", "订单 123", "合同正文测试", "PDF fixture 128"):
            self.assertIn(text, content)

    def test_draft_revisions_guard_submission(self):
        thread = "draft-thread"
        draft = self.ok("draft", thread=thread, text="first", revision=0)
        changed = self.ok("draft", thread=thread, text="second", revision=draft["revision"])
        self.assertIn(
            "error", self.request("submit", thread=thread, text="first", mode="ask", revision=draft["revision"])
        )
        self.assertEqual(self.ok("view", thread=thread)["draft"]["revision"], changed["revision"])
        self.assertEqual(self.ok("view", thread=thread)["draft"]["text"], "second")

    def test_selected_external_directory_is_read_only_and_scoped_to_the_conversation(self):
        directory = self.base.resolve() / "下载资料"
        directory.mkdir()
        source = directory / "原文件.txt"
        source.write_text("项目外的测试内容")
        hidden = self.base.resolve() / "未授权.txt"
        hidden.write_text("不可读取")
        link = directory / "跳转.txt"
        link.symlink_to(hidden)
        denied = directory / "策略禁止.txt"
        denied.write_text("策略保护的内容")
        policy = self.workspace / ".praxis" / "permissions.json"
        policy.parent.mkdir(exist_ok=True)
        policy.write_text(json.dumps({"filesystem": [{"path": str(denied), "access": "deny"}]}))
        workbook = Workbook()
        workbook.active.append(["销量", 42])
        workbook.save(directory / "报表.xlsx")
        workbook.close()
        self.close()
        calls = [
            ("read", {"path": str(source)}),
            ("list_files", {"path": str(directory)}),
            ("inspect_data_file", {"path": str(directory / "报表.xlsx")}),
            ("read", {"path": str(link)}),
            ("read", {"path": str(denied)}),
            ("write", {"path": str(source), "content": "不能写入"}),
        ]
        self.script.write_text(
            json.dumps(
                [
                    {
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "tool_call",
                                "call_id": "discover",
                                "name": "discover_tools",
                                "input": {"query": "inspect_data_file"},
                            }
                        ],
                    },
                    {
                        "content": "",
                        "tool_calls": [
                            {"type": "tool_call", "call_id": f"directory-{index}", "name": name, "input": arguments}
                            for index, (name, arguments) in enumerate(calls)
                        ],
                    },
                    {"content": "已核对。"},
                ]
            )
        )
        self.launch()
        self.ok("submit", thread="granted", revision=0, text="读取资料", mode="on-request",
                external_read_dirs=[str(directory)])
        allowed = self.wait_for("completed", "granted")
        results = [item["payload"] for item in allowed["items"] if item["kind"] == "tool_result"]
        for tool, fragment in (("read", "项目外的测试内容"), ("list_files", "原文件.txt"),
                               ("inspect_data_file", "销量")):
            result = next(item for item in results if item["name"] == tool and item["status"] == "ok")
            self.assertIn(fragment, json.dumps(result, ensure_ascii=False))
        self.assertEqual((results[0]["name"], results[0]["status"]), ("discover_tools", "ok"))
        self.assertEqual(sum(item["status"] == "ok" for item in results[1:]), 3)
        self.assertEqual(source.read_text(), "项目外的测试内容")
        listing = next(item for item in results if item["name"] == "list_files")
        self.assertNotIn(denied.name, json.dumps(listing, ensure_ascii=False))

        for thread, revision in (("ungranted", 0), ("granted", allowed["draft_revision"])):
            self.ok("submit", thread=thread, revision=revision, text="读取资料", mode="on-request")
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                view = self.ok("view", thread=thread)
                if (view["turn"] and view["turn"]["status"] == "completed" and not view["busy"]
                        and view["turn"]["id"] != allowed["turn"]["id"]):
                    results = [item["payload"] for item in view["items"]
                               if item["kind"] == "tool_result" and item["turn"] == view["turn"]["id"]]
                    self.assertEqual((results[0]["name"], results[0]["status"]), ("discover_tools", "ok"))
                    self.assertEqual(len(results[1:]), len(calls))
                    self.assertTrue(all(item["status"] != "ok" for item in results[1:]))
                    break
                time.sleep(0.08)
            else:
                self.fail(f"external directory check did not finish in {thread}")

    def test_desktop_modes_edit_external_files_only_after_approval_or_full_access(self):
        target = self.base.resolve() / "桌面说明.txt"
        self.close()
        self.script.write_text(
            json.dumps(
                [
                    {
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "tool_call",
                                "call_id": "inside",
                                "name": "write",
                                "input": {"path": "local.txt", "content": "inside"},
                            },
                            {
                                "type": "tool_call",
                                "call_id": "outside",
                                "name": "write",
                                "input": {"path": str(target), "content": "outside"},
                            },
                        ],
                    },
                    {"content": "本轮结束。"},
                ]
            )
        )
        self.launch()
        for mode in ("ask", "on-request", "bypass"):
            with self.subTest(mode=mode):
                target.unlink(missing_ok=True)
                thread = "desktop-" + mode
                self.ok("submit", thread=thread, text="编辑两份说明", mode=mode, revision=0, desktop_approval=True)
                if mode != "bypass":
                    self.wait_for("paused", thread)
                    pending = self.ok("view", thread=thread, mode=mode, desktop_approval=True)["turn"]
                    self.assertEqual((self.workspace / "local.txt").read_text(), "inside")
                    self.assertFalse(target.exists())
                    self.assertEqual(len(pending["pending"]), 1)
                    self.ok("decide", thread=thread, turn=pending["id"], pause=pending["status_seq"],
                            request=pending["pending"][0]["seq"], verdict="allow", mode=mode, desktop_approval=True)
                done = self.wait_for("completed", thread)
                self.assertEqual(done["turn"]["full_access"], mode == "bypass")
                self.assertEqual(target.read_text(), "outside")
                if mode == "bypass":
                    self.assertFalse(any(item["kind"] == "approval_request" for item in done["items"]))

    def test_switch_to_automatic_rechecks_a_pending_tool_under_the_same_turn(self):
        thread = "mode-thread"
        selected = self.ok(
            "submit", thread=thread, text="写报告", mode="ask", revision=0, model="deepseek-flash", effort="low"
        )
        self.assertTrue(selected["accepted"])
        waiting = self.wait_for("paused", thread)
        original = waiting["turn"]
        self.assertEqual(original["effort"], "low")
        self.assertFalse((self.workspace / "report.txt").exists())
        self.ok("mode", thread=thread, mode="on-request", turn=original["id"], pause=original["status_seq"])
        done = self.wait_for("completed", thread)
        self.assertEqual(done["turn"]["id"], original["id"])
        self.assertEqual(done["turn"]["effort"], "low")
        self.assertEqual((self.workspace / "report.txt").read_text(), "accepted\n")
        self.assertFalse(any(item["kind"] == "approval_decision" for item in done["items"]))

    def test_switch_during_model_stream_changes_the_next_tool_decision(self):
        thread = "running-mode"
        self.ok("submit", thread=thread, text="写报告", mode="ask", revision=0)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            current = self.ok("view", thread=thread, mode="ask")
            if current["turn"] and current["turn"]["status"] == "running":
                break
            time.sleep(0.02)
        else:
            self.fail("did not observe a running turn")
        self.assertEqual(self.ok("mode", thread=thread, mode="on-request")["outcome"], "next_dispatch")
        done = self.wait_for("completed", thread)
        self.assertEqual(done["turn"]["id"], current["turn"]["id"])
        self.assertFalse(any(item["kind"] == "approval_request" for item in done["items"]))
        self.assertEqual((self.workspace / "report.txt").read_text(), "accepted\n")

    def test_live_review_accepts_a_human_decision_at_the_exact_pause(self):
        self.exercise_live_review(change_mode=False)

    def test_review_model_setting_only_uses_explicit_flash_or_legacy_environment_opt_in(self):
        from bridge import Bridge, WorkbenchModel

        bridge = Bridge(None)
        self.addCleanup(bridge.temporary_config.cleanup)

        def direct_selection(_, model, **options):
            return WorkbenchModel(model, "deepseek", "direct"), "test-key"

        with patch.object(bridge, "select_model", side_effect=direct_selection):
            self.exercise_review_model_setting(bridge)

    def exercise_review_model_setting(self, bridge):
        with (
            patch("bridge.os.environ", {"PRAXIS_APPROVAL_MODEL": "deepseek-flash"}),
            patch.object(bridge, "direct_config") as store,
            patch("bridge.model_from_spec"),
            patch("bridge.model_adapter_for") as adapter,
            patch("bridge.ModelApprovalReviewer") as reviewer,
            patch("bridge.build_session") as session,
        ):
            bridge.model_session(
                self.workspace, "prefs", "on-request", None, "deepseek-v4-pro", None, review_model=""
            )
            reviewer.assert_not_called()
            self.assertIsNone(session.call_args.kwargs["approval_reviewer"])
            bridge.model_session(self.workspace, "prefs", "on-request", None, "deepseek-v4-pro", None)
            self.assertEqual(
                [call.args for call in store.call_args_list],
                [("deepseek-v4-pro",), ("deepseek-v4-pro",), ("deepseek-flash",)],
            )
            adapter.assert_called_once_with(store.return_value.resolve_spec.return_value, "test-key")
            reviewer.assert_called_once_with(
                adapter.return_value, unit_costs=store.return_value.resolve_spec.return_value.cost,
            )
            self.assertIs(session.call_args.kwargs["approval_reviewer"], reviewer.return_value)

        with (
            patch("bridge.os.environ", {}),
            patch.object(bridge, "direct_config") as store,
            patch("bridge.model_from_spec"),
            patch("bridge.model_adapter_for") as adapter,
            patch("bridge.ModelApprovalReviewer") as reviewer,
            patch("bridge.build_session"),
        ):
            bridge.model_session(
                self.workspace, "prefs", "on-request", None, "deepseek-flash", None, review_model="deepseek-flash"
            )
            adapter.assert_called_once_with(store.return_value.resolve_spec.return_value, "test-key")
            reviewer.assert_called_once_with(
                adapter.return_value, unit_costs=store.return_value.resolve_spec.return_value.cost,
            )

        with self.assertRaisesRegex(ValueError, "审查模型"):
            asyncio.run(bridge.handle({"op": "view", "workspace": str(self.workspace), "review_model": "other"}))

    def test_live_review_allows_switching_back_to_manual_at_the_exact_pause(self):
        self.exercise_live_review(change_mode=True)

    def exercise_live_review(self, *, change_mode):
        from bridge import Bridge

        from praxis.interfaces.sdk import ScriptedAdapter, load_scripted_responses, open_session

        class WaitingReviewer:
            async def review(self, request):
                await asyncio.Future()

        script = self.base / "review-responses.json"
        script.write_text(
            json.dumps(
                [
                    {
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "tool_call",
                                "call_id": "discover",
                                "name": "discover_tools",
                                "input": {"query": "web_fetch"},
                            }
                        ],
                    },
                    {
                        "content": "准备读取文档。",
                        "tool_calls": [
                            {
                                "type": "tool_call",
                                "call_id": "docs",
                                "name": "web_fetch",
                                "input": {"url": "https://docs.example.org/schema", "render": False},
                            }
                        ],
                    },
                    {"content": "文档读取未获批准。"},
                ]
            ),
            encoding="utf-8",
        )

        class ReviewBridge(Bridge):
            def model_session(
                self, root, thread, mode, turn, model, effort, *, review_model, access, bundle, enable_memory,
            ):
                return open_session(
                    root,
                    ScriptedAdapter(load_scripted_responses(script)),
                    thread_id=thread,
                    mode=mode,
                    access=access,
                    mcp=bundle,
                    approval_reviewer=WaitingReviewer(),
                )

        async def exercise():
            bridge = ReviewBridge(script)
            fields = {"workspace": str(self.workspace), "thread": "live-review", "mode": "on-request"}

            async def request(op, **extra):
                return await bridge.handle({"op": op, **fields, **extra})

            try:
                await request("submit", text="读取资料", revision=0)
                async with asyncio.timeout(4):
                    while True:
                        current = await request("view")
                        turn = current["turn"]
                        if turn and turn.get("reviewing"):
                            break
                        await asyncio.sleep(0.02)
                self.assertTrue(current["busy"])
                request_seq = turn["pending"][0]["seq"]
                self.assertEqual(turn["reviewing"], request_seq)
                original = {"turn": turn["id"], "pause": turn["status_seq"]}
                if change_mode:
                    op, action = "mode", {"mode": "ask"}
                else:
                    op, action = "decide", {"request": request_seq, "verdict": "deny"}
                with self.assertRaises(ValueError):
                    await request(op, **{**original, "pause": original["pause"] - 1}, **action)
                self.assertTrue((await request(op, **original, **action))["accepted"])
                await asyncio.wait_for(next(iter(bridge.tasks.values())), timeout=4)
                final = await request("view", **({"mode": "ask"} if change_mode else {}))
                reviews = [item["payload"] for item in final["review"] if item["kind"] == "approval_review"]
                self.assertEqual([p["phase"] for p in reviews], ["started", "finished"])
                self.assertEqual({p["request_seq"] for p in reviews}, {request_seq})
                self.assertEqual(reviews[-1]["verdict"], "superseded")
                if change_mode:
                    self.assertEqual(final["turn"]["requested_mode"], "ask")
                    self.assertTrue(final["turn"]["pending"])
                else:
                    facts = [i["payload"] for i in final["review"] if i["kind"] == "approval_decision"]
                    self.assertEqual([(p["source"], p["decision"]) for p in facts], [("user", "deny")])
                    self.assertEqual(final["turn"]["status"], "completed")
            finally:
                for task in bridge.tasks.values():
                    task.cancel()
                await asyncio.gather(*bridge.tasks.values(), return_exceptions=True)
                bridge.temporary_config.cleanup()

        with patch("bridge.send"), patch.dict(os.environ, {"PRAXIS_CONFIG_DIR": str(self.base / "config")}):
            asyncio.run(exercise())

    def test_automatic_mode_preserves_an_explicit_ask_rule(self):
        from praxis.interfaces.sdk import PermissionPolicy, ToolRule

        folder = self.workspace / ".praxis"
        folder.mkdir()
        policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
        (folder / "permissions.json").write_text(policy.model_dump_json())
        thread = "ask-rule"
        self.ok("submit", thread=thread, text="写报告", mode="ask", revision=0)
        original = self.wait_for("paused", thread)["turn"]
        self.ok("mode", thread=thread, mode="on-request", turn=original["id"], pause=original["status_seq"])
        self.wait_for("paused", thread)
        renewed = self.ok("view", thread=thread, mode="on-request")["turn"]
        self.assertEqual(renewed["id"], original["id"])
        self.assertNotEqual(renewed["pending"][0]["seq"], original["pending"][0]["seq"])
        self.assertFalse((self.workspace / "report.txt").exists())

    def test_model_choices_and_effort_change_the_outbound_request(self):
        from praxis.adapters.models.openai_compat import OpenAICompatAdapter
        from praxis.interfaces.sdk import ModelSpec
        from praxis.protocol.models import ModelSettings

        catalog = self.ok("models")
        self.assertEqual([entry["id"] for entry in catalog], ["deepseek-flash", "deepseek-v4-pro"])
        self.assertTrue(all(entry["available"] and entry["source"] == "scripted" for entry in catalog))
        self.assertIn("max", catalog[1]["efforts"])
        self.assertIn("error", self.request("submit", thread="models", text="test", revision=0, model="unknown"))
        adapter = OpenAICompatAdapter(
            ModelSpec(
                "deepseek-v4-pro",
                base_url="https://api.deepseek.com/v1",
                provider_options={"extra_body": {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}},
            ),
            api_key="mock",
        )
        request = json.loads(adapter.build_request((), (), ModelSettings(reasoning_effort="none")).serialized_json)
        self.assertEqual(request["model"], "deepseek-v4-pro")
        self.assertNotIn("reasoning_effort", request)
        self.assertEqual(request["extra_body"]["thinking"], {"type": "disabled"})
        enabled = json.loads(adapter.build_request((), (), ModelSettings(reasoning_effort="high")).serialized_json)
        self.assertEqual(enabled["reasoning_effort"], "high")
        self.assertEqual(enabled["extra_body"]["thinking"], {"type": "enabled"})


if __name__ == "__main__":
    unittest.main()
