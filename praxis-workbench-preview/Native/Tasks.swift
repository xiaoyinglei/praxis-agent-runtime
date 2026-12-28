import Foundation

extension Workbench {
    func receive(_ p: JSON) {
        guard let w = workspaces.first(where: { $0.path == p["workspace"].string }),
            let c = threads.first(where: { $0.workspace == w.id && $0.runtimeId == p["thread"].string })
        else { return }
        switch p["event"].string {
        case "stream":
            c.stream(p)
            if p["phase"].string == "commit" { Task { await refresh(c) } }
        case "operation_error":
            if let previous = c.previousMode { c.mode = previous }
            c.previousMode = nil
            c.message = p["message"].string
            c.submission = nil
        case "settled":
            c.sending = false
            c.busy = false
            c.previousMode = nil
            if c.dirty && c.submission == nil { scheduleDraft(c) }
            if c.committed == nil { c.clearStream() }
            Task { await refresh(c) }
        default: break
        }
    }

    func refresh(_ c: Conversation) async {
        guard !c.refreshing else { return }
        c.refreshing = true
        defer { c.refreshing = false }
        do {
            var fields: [String: Any] = [:]
            if c.loaded {
                fields["after"] = c.cursor
            } else if !c.following, let anchor = c.anchor {
                fields["around"] = anchor
            }
            let view = try await call(.view, c, fields)
            let items = view["items"].array
            let first = !c.loaded
            if first { c.hasOlder = view["has_more"].bool }
            let next = view["turn"]
            let changed =
                first || !items.isEmpty || c.turn["status_seq"].int != next["status_seq"].int
                || c.turn["id"].string != next["id"].string || c.turn["reviewing"].int != next["reviewing"].int
            if changed {
                c.append(items)
                c.turn = next
                if first || !items.isEmpty {
                    c.plan = view["plan"]
                    c.review = view["review"].array.map(Record.init)
                    c.reviewTurn = view["review_turn"].string
                }
                if c.previousMode == nil && ["running", "paused", "interrupted"].contains(c.status) {
                    if next["full_access"].bool {
                        c.mode = "full"
                    } else if c.mode == "full" || !next["requested_mode"].isNull {
                        c.mode = next["requested_mode"].string == "on-request" ? "auto" : "manual"
                    }
                }
                if !first && (current !== c || !c.following)
                    && items.contains(where: { $0["kind"].string != "chat_draft" })
                {
                    c.unread = true
                }
                objectWillChange.send()
                saveSoon()
            }
            if c.busy != view["busy"].bool { c.busy = view["busy"].bool }
            if !c.writing && (first || view["draft_revision"].int > c.revision || c.submission != nil) {
                c.mergeDraft(view)
                if c.submission != nil && !c.running { c.submission = nil }
                if c.dirty && c.submission == nil { scheduleDraft(c) }
                saveSoon()
            }
            if first {
                c.loaded = true
                if c.dirty && !c.conflict { scheduleDraft(c) }
            }
        } catch {
            if c.message != error.localizedDescription { c.message = error.localizedDescription }
        }
    }

    func loadOlder(_ c: Conversation) async {
        guard !c.loadingOlder, let before = c.records.first?.id else { return }
        c.loadingOlder = true
        defer { c.loadingOlder = false }
        do {
            let data = try await call(.view, c, ["before": before])
            c.following = false
            let old = c.visible.first?.id
            c.append(data["items"].array)
            c.hasOlder = data["has_more"].bool
            c.scrollTarget = old
        } catch { c.message = error.localizedDescription }
    }

    func edit(_ c: Conversation, _ text: String) {
        c.draft = text
        c.dirty = true
        scheduleDraft(c)
        saveSoon()
    }
    func insert(_ c: Conversation, _ text: String) {
        edit(c, c.draft.isEmpty ? text : c.draft + "\n\n" + text)
        c.selection = NSRange(location: c.draft.utf16.count, length: 0)
        c.focus = UUID()
    }
    func scheduleDraft(_ c: Conversation) {
        c.autosave?.cancel()
        guard c.loaded && !c.conflict && c.submission == nil else { return }
        c.autosave = Task {
            do {
                try await Task.sleep(nanoseconds: 420_000_000)
                if c.dirty && c.submission == nil { try await writeDraft(c) }
            } catch is CancellationError {} catch { c.message = error.localizedDescription }
        }
    }

    func writeDraft(_ c: Conversation, _ operation: Operation = .draft, _ fields: [String: Any] = [:]) async throws {
        while c.writing { try await Task.sleep(nanoseconds: 20_000_000) }
        guard c.loaded && !c.conflict && c.submission == nil else { throw WorkbenchError("请先核对草稿或等待发送完成。") }
        if operation == .draft && fields.isEmpty && !c.dirty { return }
        c.writing = true
        defer { c.writing = false }
        let text = c.draft
        var request = fields
        request["revision"] = c.revision
        request["text"] = text
        do {
            let saved = try await call(operation, c, request)
            c.revision = saved["revision"].int
            c.attachments = saved["attachments"].array
            c.skill = saved["skill"].raw as? String
            c.shareBrowser = saved["share_browser"].bool
            c.dirty = c.draft != text
            if c.dirty { scheduleDraft(c) }
            save()
        } catch {
            if error.localizedDescription.contains("revision changed") || error.localizedDescription.contains("版本") {
                c.conflict = true
                if let response = try? await call(.view, c, ["after": c.cursor]) {
                    c.revision = response["draft_revision"].int
                    c.attachments = response["draft"]["attachments"].array
                    c.skill = response["draft"]["skill"].raw as? String
                    c.shareBrowser = response["draft"]["share_browser"].bool
                }
                save()
            }
            throw error
        }
    }
    func setSkill(_ name: String?) async throws {
        guard let c = current else { throw WorkbenchError("请先新建任务。") }
        try await writeDraft(c, .draft, ["skill": name as Any? ?? NSNull()])
    }
    func setBrowser(_ enabled: Bool) async throws {
        guard let c = current else { throw WorkbenchError("请先新建任务。") }
        try await writeDraft(c, .draft, ["share_browser": enabled])
    }
    func canSubmit(_ c: Conversation) -> Bool {
        c.loaded && !c.conflict && !c.blocked && !c.importing && !c.actionPending
            && (!c.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !c.attachments.isEmpty)
            && (workspace?.background == true ? c.mode != "full" : selectedModel(c)?["available"].bool == true)
    }
    func submit(_ c: Conversation) async {
        guard current === c, canSubmit(c) else { return }
        let text = c.draft
        c.autosave?.cancel()
        do {
            try await writeDraft(c)
            guard current === c, c.draft == text, !c.dirty, canSubmit(c) else { return }
            c.submission = (text, c.revision)
            c.backgroundTurn = workspace?.background == true
            var fields: [String: Any] = ["text": text, "revision": c.revision]
            if !c.backgroundTurn {
                fields["model"] = selectedModel(c)?["id"].string
                if !effort(c).isEmpty { fields["effort"] = effort(c) }
            }
            c.following = true
            c.selectedReview = nil
            save()
            await perform(.submit, c, fields)
        } catch { c.message = error.localizedDescription }
    }
    func perform(_ op: Operation, _ c: Conversation, _ fields: [String: Any]) async {
        guard !c.actionPending || op == .cancel else { return }
        var request = fields
        request["background"] = c.backgroundTurn || c.turn["host_owned"].bool
        let starts = [.submit, .resume, .verify].contains(op)
        if starts { c.sending = true }
        c.actionPending = true
        c.message = ""
        defer { c.actionPending = false }
        do {
            _ = try await call(op, c, request)
        } catch {
            if starts { c.sending = false }
            if op == .submit { c.submission = nil }
            c.message = error.localizedDescription
        }
        await refresh(c)
    }
    func setMode(_ mode: String, _ c: Conversation) async {
        guard c.mode != mode && c.previousMode == nil && !(c.blocked && c.turn["host_owned"].bool) else { return }
        if !c.blocked {
            c.mode = mode
            if mode != "full" && current === c { modeChoice = mode }
            save()
            return
        }
        guard c.mode != "full" && mode != "full" else { return }
        let previous = c.mode
        c.previousMode = previous
        c.mode = mode
        let approval = c.status == "paused" && c.turn["reason"].string == "approval_required"
        let fields: [String: Any] = approval ? ["pause": c.turn["status_seq"].int, "turn": c.turn["id"].string] : [:]
        do {
            let result = try await call(.mode, c, fields)
            if !result["accepted"].bool { c.previousMode = nil }
            if current === c { modeChoice = mode }
            save()
        } catch {
            c.mode = previous
            c.previousMode = nil
            c.message = error.localizedDescription
        }
        await refresh(c)
    }
}
