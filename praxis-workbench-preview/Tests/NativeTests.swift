import Foundation

@main struct NativeTests {
    @MainActor static func main() throws {
        try testPreferences()
        testPendingResolutions()
        let c = Conversation(
            JSON([
                "id": "t", "runtimeId": "r", "workspace": "w", "draft": "下一轮", "draftDirty": true,
                "draftConflict": true, "mode": "never", "caret": [1, 2, "none"],
            ]))
        precondition(c.mode == "manual" && c.selection.location == 1)
        c.mergeDraft(JSON(["draft_revision": 12, "draft": ["text": "previous", "editable": false, "turn": "old"]]))
        precondition(c.draft == "下一轮" && c.revision == 12 && !c.conflict && c.dirty)
        c.mergeDraft(JSON(["draft_revision": 13, "draft": ["text": "other", "editable": true]]))
        precondition(c.conflict && c.draft == "下一轮")
        c.submission = ("下一轮", 13)
        c.mergeDraft(JSON(["draft_revision": 14, "draft": ["text": "下一轮", "turn": "ok", "editable": false]]))
        precondition(c.draft.isEmpty && !c.dirty && c.submission == nil)
        c.stream(JSON(["phase": "start", "attempt": "a"]))
        c.stream(JSON(["phase": "progress", "attempt": "a", "activity": "reasoning", "text": "secret"]))
        c.stream(JSON(["phase": "text", "attempt": "b", "text": "stale"]))
        precondition(c.preview.isEmpty && c.activity == "reasoning")
        c.stream(JSON(["phase": "text", "attempt": "a", "text": "reply"]))
        c.stream(JSON(["phase": "commit", "attempt": "a", "seq": 3]))
        c.append([JSON(["seq": 3, "kind": "model_response", "payload": ["content": "reply"]])])
        precondition(c.preview.isEmpty && c.records.count == 1)
        c.append([
            JSON(["seq": 1, "kind": "tool_dispatch", "id": "call"]),
            JSON(["seq": 2, "kind": "tool_result", "payload": ["dispatch_id": "call"]]),
        ])
        precondition(c.visible.map(\.id) == [2, 3])
        precondition(
            Usage(JSON(["input_tokens": 1, "output_tokens": 0, "cached_input_tokens": 0, "source": "provider"]))?.cache
                == nil)
        precondition(hunks("--- x\n+++ y\n@@ a @@\n-0\n+1\n@@ b @@\n+2") == ["@@ a @@\n-0\n+1", "@@ b @@\n+2"])
        c.draft = "末尾🌱"
        c.selection = NSRange(location: 4, length: 0)
        precondition(c.clampedSelection == c.selection)
        c.selection = NSRange(location: 77, length: 9)
        precondition(c.clampedSelection == NSRange(location: 4, length: 0))
        c.submission = ("first", 14)
        c.dirty = true
        c.mergeDraft(JSON(["draft_revision": 15, "draft": ["text": "first", "turn": "a", "editable": false]]))
        precondition(c.submission == nil && c.draft == "末尾🌱" && c.dirty && !c.conflict)
        c.loaded = true
        c.turn = JSON(["id": "t", "started_at": 100.0, "status": "running"])
        c.stream(JSON(["phase": "start", "attempt": "second"]))
        precondition(c.progressStart == Date(timeIntervalSince1970: 100) && !c.canManageDirectories)
        precondition(c.elapsed(at: Date(timeIntervalSince1970: 136)) == 36)
        c.turn = JSON(["status": "paused", "started_at": 100.0, "updated_at": 115.0])
        precondition(c.elapsed() == 15)
        c.turn = JSON(["status": "completed", "started_at": 100.0, "finished_at": 130.0])
        precondition(c.elapsed() == 30)
        c.turn = JSON(["status": "completed", "started_at": 100.0])
        precondition(c.elapsed() == nil)
        c.turn = JSON(["id": "t", "status": "paused", "pending": [["seq": 5]]])
        c.mode = "auto"
        let approval = Record(
            JSON([
                "turn": "t", "seq": 5, "kind": "approval_request",
                "payload": [
                    "name": "verify_changes", "reviewable": true, "command_preview": "python3 -m unittest",
                ],
            ]))
        precondition(approval.approvalPreview == "python3 -m unittest" && c.progressTitle == "等待审批")
        c.review = [
            Record(
                JSON([
                    "turn": "t", "kind": "approval_review",
                    "payload": [
                        "request_seq": 5, "phase": "finished", "verdict": "human",
                        "reason": "Automatic review limit reached for this turn.",
                    ],
                ]))
        ]
        precondition(c.canRetryReview(approval, flash: true) && !c.canRetryReview(approval, flash: false))
        c.turn = JSON()
        precondition(c.canManageDirectories && !c.canRetryReview(approval, flash: true))
        let failed = Record(
            JSON([
                "check": "Tests", "verification": "failed", "payload": ["status": "ok", "evidence": ["exit_code": 1]],
            ]))
        precondition(failed.verificationTitle == "Tests · 未通过 · 退出码 1")
        func makeRecord(_ kind: String, _ payload: [String: Any]) -> Record {
            Record(JSON(["turn": "t", "kind": kind, "payload": payload]))
        }
        let searchError = makeRecord("tool_result", [
            "name": "web_search", "status": "error",
            "error": ["code": "web_search_unconfigured", "message": "Search is not configured."],
        ])
        precondition(searchError.errorCode == "web_search_unconfigured")
        precondition(makeRecord("tool_result", ["status": "ok"]).errorCode.isEmpty)
        let usage = UsageReport(
            [
                makeRecord("model_attempt", ["outcome": "succeeded"]),
                makeRecord(
                    "model_response",
                    [
                        "usage": [
                            "source": "provider", "input_tokens": 200, "output_tokens": 25, "cached_input_tokens": 0,
                            "cache_reported": true,
                        ]
                    ]),
                makeRecord("model_attempt", ["outcome": "failed"]),
                makeRecord("approval_review", ["phase": "started"]),
                makeRecord(
                    "approval_review",
                    [
                        "phase": "finished",
                        "usage": [
                            "source": "provider", "input_tokens": 50, "output_tokens": 5, "cached_input_tokens": 25,
                            "cache_reported": true,
                        ],
                    ]),
                makeRecord("summary", ["usage": ["source": "estimated", "input_tokens": 40, "output_tokens": 4]]),
            ], "t")
        precondition(usage.calls.count == 4 && usage.ratio == 10 && usage.cache == 25)
        precondition(usage.summary.contains("用量不完整") && usage.summary.contains("含估算"))
        precondition(usage.reported[0].sourceLabel(model: "scripted").contains("样例"))
        precondition(Usage(JSON(["input_tokens": 0, "output_tokens": 1]))?.sourceLabel(model: "") == "来源未记录")
        let context = Conversation(JSON(["id": "ctx", "workspace": "w", "runtimeId": "r"]))
        let model = JSON(["context_tokens": 10_000, "default_compact_tokens": 8_000])
        precondition(ContextUsage(context, model: model).used == nil)
        context.loaded = true
        precondition(ContextUsage(context, model: model).caption == "0%")
        context.records = [
            makeRecord("model_response", ["usage": ["input_tokens": 2600, "output_tokens": 8]]),
            makeRecord("model_response", ["usage": ["input_tokens": 53, "output_tokens": 4]]),
        ]
        let last = ContextUsage(context, model: model)
        precondition(last.used == 53 && last.caption == "<1%" && last.limit == 8000)
        precondition(ContextUsage(context, model: nil).percent == nil)
        context.liveUsage = Usage(JSON(["input_tokens": 3000, "output_tokens": 10]))
        precondition(ContextUsage(context, model: model).caption == "30%")
        context.liveUsage = nil
        context.review = [Record(JSON(["seq": 10, "kind": "model_response", "payload": ["input_estimate": 800]]))]
        precondition(ContextUsage(context, model: model).used == 800)
        context.review.append(Record(JSON(["seq": 11, "kind": "summary"])))
        precondition(ContextUsage(context, model: model).used == nil)
        try testRestoration()
        print("Native state regression checks passed")
    }
}

private func testPendingResolutions() {
    let interrupted = JSON(["status": "interrupted", "unknown": ["same"]] as [String: Any])
    precondition(PendingResolution.read(from: interrupted).isEmpty)
    let turn = JSON(["resolutions": [
        ["id": "first", "call": "same", "window": 1, "actions": ["keep_current"]],
        ["id": "second", "call": "same", "window": 3, "actions": ["restore_original"]],
        ["id": "inspect", "call": "third", "window": 6, "actions": []],
    ]] as [String: Any])
    let rows = PendingResolution.read(from: turn)
    precondition(rows.count == 3 && rows[0].title != rows[1].title)
    precondition(PendingResolution.accepts(["first": "keep_current"], in: rows))
    precondition(PendingResolution.accepts(["second": "restore_original"], in: rows))
    precondition(!PendingResolution.accepts(["first": "keep_current", "second": "restore_original"], in: rows))
    precondition(!PendingResolution.accepts(["same": "keep_current"], in: rows))
    precondition(!PendingResolution.accepts(["first": "restore_original"], in: rows))
    precondition(!PendingResolution.accepts(["inspect": "confirm_ok"], in: rows))
    precondition(!PendingResolution.accepts([:], in: rows))
}

@MainActor private func testRestoration() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let url = root.appendingPathComponent("state.json")
    let legacy: [String: Any] = [
        "version": 1, "workspace": "w", "active": "a", "modeChoice": "full",
        "workspaces": [["id": "w", "title": "测试", "path": root.path]],
        "threads": [
            [
                "id": "a", "workspace": "w", "runtimeId": "t", "draft": "旧草稿", "mode": "manual", "follow": false,
                "anchor": ["id": "item-54"],
            ]
        ],
    ]
    try JSONSerialization.data(withJSONObject: legacy).write(to: url)
    let store = Workbench(stateURL: url)
    guard let thread = store.current else { preconditionFailure("lost active thread") }
    precondition(thread.mode == "manual" && thread.anchor == 54 && thread.draft == "旧草稿" && !store.guide)
    store.modeChoice = "manual"
    try store.applyApproval("full", original: "full")
    precondition(thread.mode == "manual" && store.modeChoice == "manual")
    do {
        try store.applyApproval("full", original: "auto")
        preconditionFailure("stale approval change accepted")
    } catch is WorkbenchError {}
    store.modelChoice = "old"
    store.applyModelDefaults(defaultID: "new", effort: "high", target: nil)
    precondition(store.modelChoice.isEmpty && thread.model.isEmpty && store.effortChoice == "high")
    store.temporaryGitHub.insert("w")
    precondition(store.usesGitHubCLI(store.workspace))
    store.updateProject(\.enableMemory, true)
    let reloaded = Workbench(stateURL: url)
    precondition(!reloaded.usesGitHubCLI(reloaded.workspace) && reloaded.workspace?.enableMemory == true)
    precondition(reloaded.current?.mode == "manual" && reloaded.current?.anchor == 54)
    let protected = Data("unknown".utf8)
    try protected.write(to: url)
    let bad = Workbench(stateURL: url)
    precondition(!bad.save() && !bad.saved)
    let retained = try Data(contentsOf: url)
    precondition(retained == protected)
}
