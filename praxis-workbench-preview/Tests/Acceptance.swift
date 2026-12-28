import AppKit
import Foundation

// Only linked into the separate acceptance executable. Use a disposable workspace.
@MainActor func runAcceptance(_ store: Workbench, _ window: NSWindow) async {
    guard let path = ProcessInfo.processInfo.environment["PRAXIS_TEST_ROOT"] else { exit(2) }
    guard let model = ProcessInfo.processInfo.environment["PRAXIS_TEST_MODEL"] else { exit(2) }
    let root = URL(fileURLWithPath: path)
    func capture(_ name: String, _ target: NSWindow) async throws {
        try await Task.sleep(nanoseconds: 350_000_000)
        try captureContent(target, to: root.appendingPathComponent(name + ".png"))
    }
    do {
        let restoring = store.current != nil
        if !restoring {
            try await capture("Welcome", window)
            store.guideStep = 1
            store.preferences("general")
            try await Task.sleep(nanoseconds: 400_000_000)
            if let pref = NSApp.windows.first(where: { $0.title == "Praxis 设置" }) {
                try await capture("Settings", pref)
            }
            store.closeSettings()
            store.guideStep = 2
            try await store.open(root.appendingPathComponent("Studio").path)
            guard store.models.contains(where: { $0["id"].string == model && $0["available"].bool }) else {
                throw WorkbenchError("No available model. " + store.modelError)
            }
            store.finishGuide(skip: false)
        }
        guard let c = store.current else { throw WorkbenchError("No active thread") }
        for _ in 0..<100 where !c.loaded { try await Task.sleep(nanoseconds: 100_000_000) }
        guard c.loaded else { throw WorkbenchError("Initial view failed. " + c.message) }
        if !restoring {
            c.model = model
            c.mode = "auto"
            try await capture("Workspace", window)
            store.edit(
                c,
                "请读取 stats.py，修复 median 在未排序输入、偶数长度及空输入时的行为。空输入必须抛出 ValueError，不改变传入列表。只修改 stats.py，使用 apply_patch，运行 python3 -m unittest 验证，并简要报告结果。只在当前目录工作，不要联网或提交。"
            )
            guard store.canSubmit(c) else { throw WorkbenchError("Submit disabled") }
            await store.submit(c)
        }
        for _ in 0..<300 {
            if !c.message.isEmpty { throw WorkbenchError(c.message) }
            if !c.running && !c.status.isEmpty { break }
            try await Task.sleep(nanoseconds: 1_000_000_000)
        }
        await store.refresh(c)
        let report = UsageReport(c.review, c.turn["id"].string)
        let toolResults = c.records.filter { $0.kind == "tool_result" }
        let data: [String: Any] = [
            "turn": c.turn["id"].string, "model": c.turn["model"].string, "status": c.status, "thread": c.runtimeId,
            "providerCalls": report.reported.filter { $0.source == "provider" }.count,
            "usage": report.summary, "reason": c.turn["reason"].string,
            "results": toolResults.map { ["tool": $0.tool, "status": $0.payload["status"].string] },
        ]
        let evidence = JSON(data).pretty
        print(evidence)
        try evidence.write(
            to: root.appendingPathComponent(restoring ? "restored.json" : "result.json"), atomically: true,
            encoding: .utf8)
        store.inspect(.overview)
        try await capture(restoring ? "Restored" : "Result", window)
        guard !c.reviewTurn.isEmpty, c.status == "completed", c.turn["model"].string == model,
            report.reported.contains(where: { $0.source == "provider" && $0.output > 0 }), !toolResults.isEmpty
        else {
            throw WorkbenchError("Missing completed model/tool evidence")
        }
        let diff = try await store.call(.turnDiff, c, ["turn": c.reviewTurn])
        guard !diff["snapshot"].string.isEmpty, diff["files"].array.contains(where: { $0["path"].string == "stats.py" })
        else {
            throw WorkbenchError("Missing stats.py in turn snapshot")
        }
        let summary = JSON(
            [
                "snapshot": diff["snapshot"].string, "partial": diff["partial"].bool,
                "files": diff["files"].array.map { $0["path"].string },
            ] as [String: Any]
        ).pretty
        try summary.write(to: root.appendingPathComponent("snapshot.json"), atomically: true, encoding: .utf8)
        store.inspect(.changes)
        try await capture("Changes", window)
        if restoring {
            store.preferences("general")
            try await Task.sleep(nanoseconds: 400_000_000)
            guard let pref = NSApp.windows.first(where: { $0.title == "Praxis 设置" }) else {
                throw WorkbenchError("Missing settings window")
            }
            try await capture("General", pref)
            store.closeSettings()
            store.appearance = "dark"
            window.setContentSize(NSSize(width: 760, height: 540))
            c.inspector = false
            try await capture("Compact", window)
        }
        store.stop()
        exit(0)
    } catch {
        print("Acceptance failed", error.localizedDescription)
        store.stop()
        exit(1)
    }
}
