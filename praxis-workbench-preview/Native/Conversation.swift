import SwiftUI

// The standalone Command Line Tools SDK can lack the SwiftUI State macro plugin.
typealias ViewState<Value> = SwiftUI.State<Value>

struct Workspace: Identifiable, Codable {
    var id, path, title, branch: String
    var background = false
    var enableMemory = false
    var githubCLI = false
    init(_ p: JSON) {
        id = p["id"].raw as? String ?? UUID().uuidString
        path = p["path"].string
        title = p["name"].raw as? String ?? p["title"].string
        branch = p["branch"].string
        background = p["background"].bool
        enableMemory = p["enableMemory"].bool
        githubCLI = p["githubCLI"].bool
    }
}
enum ReviewTab: String, CaseIterable {
    case overview = "概览"
    case changes = "变更"
    case usage = "用量"
}

@MainActor final class Conversation: ObservableObject, Identifiable {
    nonisolated let id: String
    let workspace, runtimeId: String
    @Published var title: String
    @Published var updated: String
    @Published var trashedAt: Double?
    @Published var draft: String
    @Published var mode: String
    @Published var model: String
    @Published var effort: String
    @Published var attachments: [JSON] = []
    @Published var shareBrowser = false
    @Published var skill: String?
    @Published var dirty: Bool
    @Published var conflict: Bool
    @Published var unread: Bool
    @Published var loaded = false
    @Published var busy = false
    @Published var sending = false
    @Published var writing = false
    @Published var importing = false
    @Published var actionPending = false
    @Published var inspector: Bool
    @Published var tab: ReviewTab
    @Published var detail: Record?
    @Published var selectedReview: String?
    @Published var turn = JSON()
    @Published var plan = JSON()
    @Published var review: [Record] = []
    @Published var reviewTurn = ""
    @Published var hasOlder = false
    @Published var records: [Record] = []
    @Published var visible: [Record] = []
    @Published var preview = ""
    @Published var activity = ""
    @Published var liveUsage: Usage?
    @Published var message = ""
    @Published var scrollTarget: Int?
    @Published var following = true
    @Published var focus = UUID()
    var selection: NSRange
    var editorScroll: CGFloat
    var revision: Int
    var submission: (text: String, revision: Int)?
    var backgroundTurn: Bool
    var anchor: Int?
    var refreshing = false
    var loadingOlder = false
    var autosave: Task<Void, Never>?
    var attempt = ""
    var committed: Int?
    var streamStart: Date?
    var previousMode: String?
    var cursor: Int { records.last?.id ?? 0 }
    var status: String { turn["status"].string }
    var blocked: Bool { busy || sending || ["running", "paused", "interrupted"].contains(status) }
    var running: Bool { busy || sending || status == "running" }
    var statusText: String {
        if !turn["pending"].array.isEmpty { return "等待审批" }
        if running { return "进行中" }
        return ["paused": "已暂停", "completed": "已完成", "failed": "失败", "cancelled": "已取消", "interrupted": "可恢复"][status]
            ?? "待发起"
    }
    var clampedSelection: NSRange {
        let count = draft.utf16.count
        let start = min(count, max(0, selection.location))
        return NSRange(location: start, length: min(max(0, selection.length), count - start))
    }
    var canManageDirectories: Bool { loaded && !running && !actionPending }
    func elapsed(at now: Date = Date()) -> Int? {
        let start = turn["started_at"].double
        let end: Double
        if let finished = turn["finished_at"].raw as? Double {
            end = finished
        } else if status == "running" || turn["reviewing"].int > 0 {
            end = now.timeIntervalSince1970
        } else if ["paused", "interrupted"].contains(status) {
            end = turn["updated_at"].double
        } else {
            return nil
        }
        return start > 0 && end >= start ? Int(end - start) : nil
    }
    var progressStart: Date? {
        let start = turn["started_at"].double
        return (status == "running" || status == "paused") && start > 0
            ? Date(timeIntervalSince1970: start) : streamStart
    }
    var progressTitle: String {
        if turn["reviewing"].int > 0 { return "正在审查权限" }
        if !turn["pending"].array.isEmpty { return "等待审批" }
        return ["reasoning": "模型正在推理", "answering": "正在生成回复", "tool_arguments": "正在准备工具"][activity]
            ?? (attempt.isEmpty ? "正在执行任务" : "等待模型响应")
    }
    var wireMode: String { ["full": "bypass", "auto": "on-request"][mode] ?? "ask" }
    var directoriesKey: String { "externalReadDirectories.\(runtimeId):" }
    init(_ p: JSON) {
        workspace = p["workspace"].string
        runtimeId = p["runtimeId"].string
        id = p["id"].raw as? String ?? (workspace + "-" + runtimeId)
        title = p["title"].raw as? String ?? "新会话"
        updated = p["updated"].raw as? String ?? Date().formatted(date: .omitted, time: .shortened)
        trashedAt = p["trashedAt"].raw as? Double
        draft = p["draft"].string
        revision = p["revision"].int
        dirty = p["draftDirty"].bool
        conflict = p["draftConflict"].bool
        unread = p["unread"].bool
        inspector = p["inspector"].bool
        tab = ["changes": ReviewTab.changes, "usage": .usage][p["view"].string] ?? .overview
        mode = ["manual", "auto", "full"].contains(p["mode"].string) ? p["mode"].string : "manual"
        model = p["model"].string
        effort = p["effort"].string
        let caret = p["caret"].array
        let start = max(0, min(p["draft"].string.utf16.count, caret.first?.int ?? 0))
        selection = NSRange(
            location: start,
            length: max(0, min(p["draft"].string.utf16.count, caret.dropFirst().first?.int ?? 0) - start))
        editorScroll = CGFloat(p["editorScroll"].double)
        following = p["follow"].raw as? Bool ?? true
        anchor = Int(p["anchor"]["id"].string.dropFirst(5))
        backgroundTurn = p["backgroundTurn"].bool
        if let text = p["submission"]["text"].raw as? String {
            submission = (text, p["submission"]["afterRevision"].int)
        }
    }
    var snapshot: [String: Any] {
        var p: [String: Any] = [
            "id": id, "workspace": workspace, "runtimeId": runtimeId, "title": title, "updated": updated,
            "draft": draft, "revision": revision, "draftDirty": dirty, "draftConflict": conflict, "mode": mode,
            "inspector": inspector, "view": tab == .overview ? "overview" : tab == .changes ? "changes" : "usage",
            "caret": [selection.location, NSMaxRange(selection), "none"] as [Any], "editorScroll": editorScroll,
            "follow": following, "backgroundTurn": backgroundTurn, "unread": unread,
        ]
        p["trashedAt"] = trashedAt
        if !model.isEmpty { p["model"] = model }
        if !effort.isEmpty { p["effort"] = effort }
        if let anchor { p["anchor"] = ["id": "item-\(anchor)"] }
        if let submission {
            p["submission"] = ["text": submission.text, "afterRevision": submission.revision] as [String: Any]
        }
        return p
    }

    func mergeDraft(_ response: JSON) {
        let saved = response["draft"]
        let next = response["draft_revision"].int
        guard next >= revision else { return }
        let editable = saved["editable"].bool
        let text = editable ? saved["text"].string : ""
        if let sent = submission, next > sent.revision, !saved["turn"].isNull, saved["text"].string == sent.text {
            if !editable && draft == sent.text { dirty = false }
            submission = nil
        }
        if !loaded || next > revision || !dirty {
            attachments = editable ? saved["attachments"].array : []
            skill = editable ? saved["skill"].raw as? String : nil
            shareBrowser = editable && saved["share_browser"].bool
            conflict = dirty && draft != text && editable && (next != revision || conflict)
            dirty = dirty && draft != text
            if !dirty && draft != text {
                draft = text
                selection = NSRange(location: text.utf16.count, length: 0)
            }
            revision = next
        }
    }
    func append(_ rows: [JSON]) {
        guard !rows.isEmpty else { return }
        var seen = Set(records.map(\.id))
        let incoming = rows.map(Record.init).filter { seen.insert($0.id).inserted }
        guard !incoming.isEmpty else { return }
        records = (records + incoming).sorted { $0.id < $1.id }
        let settled = Set(
            records.flatMap { record -> [String] in
                switch record.kind {
                case "tool_result": return [record.payload["dispatch_id"].string]
                case "tool_dispatch": return [record.payload["retry_of"].string]
                default: return []
                }
            }.filter { !$0.isEmpty })
        let hidden: Set<String> = [
            "chat_draft", "model_budget_claim", "model_budget_dispatch", "model_budget_settled",
            "approval_review", "approval_decision", "approval_consumed", "turn_review", "operator_request",
        ]
        visible = records.filter { item in
            switch item.kind {
            case "model_response": return !item.text.isEmpty
            case "model_attempt": return item.payload["outcome"].string == "failed"
            case "tool_dispatch": return !settled.contains(item.identity) && item.tool != "update_plan"
            case "tool_result": return item.tool != "update_plan" || item.payload["status"].string != "ok"
            case "turn_status": return !["running", "paused"].contains(item.payload["to"].string)
            default: return !hidden.contains(item.kind)
            }
        }
        if let committed, cursor >= committed { clearStream() }
        if title == "新会话" || title == "会话 " + runtimeId.prefix(8),
            let first = records.first(where: { $0.kind == "user_message" })
        {
            title = String(first.text.prefix(32)).replacingOccurrences(of: "\n", with: " ")
        }
        if let last = visible.last { updated = last.time.formatted(date: .omitted, time: .shortened) }
    }

    func clearStream() {
        attempt = ""
        committed = nil
        preview = ""
        activity = ""
        liveUsage = nil
        streamStart = nil
    }
    func stream(_ packet: JSON) {
        let phase = packet["phase"].string
        if phase == "start" {
            clearStream()
            attempt = packet["attempt"].pretty
            streamStart = Date()
        }
        guard attempt == packet["attempt"].pretty else { return }
        if let usage = Usage(packet["usage"]), !usage.estimated || liveUsage?.estimated != false { liveUsage = usage }
        switch phase {
        case "text":
            activity = "answering"
            preview += packet["text"].string
        case "progress": activity = packet["activity"].string
        case "commit":
            committed = packet["seq"].int
            if cursor >= packet["seq"].int { clearStream() }
        case "discard": clearStream()
        default: break
        }
    }

    func canRetryReview(_ item: Record, flash: Bool) -> Bool {
        let last = review.last {
            $0.turn == item.turn && $0.kind == "approval_review" && $0.payload["request_seq"].int == item.id
        }
        return flash && mode == "auto" && item.payload["reviewable"].bool
            && last?.payload["phase"].string == "finished"
            && last?.payload["reason"].string == "Automatic review limit reached for this turn."
            && last?.payload["verdict"].string == "human" && isPending(item)
    }

    func isPending(_ item: Record) -> Bool {
        turn["id"].string == item.turn && turn["pending"].array.contains { $0["seq"].int == item.id }
    }
}

func hunks(_ patch: String) -> [String] {
    var result: [String] = []
    for line in patch.components(separatedBy: "\n") {
        if line.hasPrefix("@@ ") {
            result.append(line)
        } else if !result.isEmpty {
            result[result.count - 1] += "\n" + line
        }
    }
    return result.map { $0.hasSuffix("\n") ? String($0.dropLast()) : $0 }
}
