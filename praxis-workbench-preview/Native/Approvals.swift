import SwiftUI

struct ApprovalCard: View {
    @EnvironmentObject var store: Workbench
    @ObservedObject var c: Conversation
    let item: Record
    var body: some View {
        let p = item.payload
        let pause = c.turn["status_seq"].int
        let matches = (c.review + c.records).filter { $0.turn == item.turn && $0.payload["request_seq"].int == item.id }
        let decision = matches.last { $0.kind == "approval_decision" }
        let review = matches.last { $0.kind == "approval_review" }
        let reviewing = c.turn["reviewing"].int == item.id
        let pending = c.isPending(item) && decision == nil
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Label("工具执行审批", systemImage: "checkmark.shield").font(.headline)
                Spacer()
                Button("请求详情 #\(item.id)") {
                    c.detail = item
                    c.inspector = true
                }.buttonStyle(.link)
            }
            if item.tool == "verify_changes" {
                let args = p["input"]
                Text("检查 · " + args["check"].string + " · 快照 " + args["checkpoint_id"].string.prefix(10)).textSelection(
                    .enabled)
            } else {
                Text(
                    item.tool + " · "
                        + p["targets"].array.map { target in
                            ["path", "url", "host", "value"].compactMap { target[$0].raw as? String }.first
                                ?? target.pretty
                        }.joined(separator: " · ")
                ).font(.system(.callout, design: .monospaced)).textSelection(.enabled)
            }
            Text(
                p["effects"].array.map {
                    [
                        "read_workspace": "读取工作区", "write_workspace": "写入工作区", "execute_process": "执行本机命令",
                        "network": "访问网络", "destructive": "可能影响现有数据",
                    ][$0.string] ?? $0.string
                }.joined(separator: " · ")
            ).foregroundStyle(.secondary)
            if !p["permission"]["reason"].string.isEmpty { Text(p["permission"]["reason"].string).textSelection(.enabled) }
            if pending {
                let preview = item.approvalPreview
                ScrollView { CodeBlock(label: "待执行内容", text: preview.isEmpty ? "（空文件）" : preview) }.frame(
                    maxHeight: 220)
            }
            if let review {
                let phase = review.payload["phase"].string
                let verdict = review.payload["verdict"].string
                Text(
                    (phase == "started"
                        ? (reviewing ? "自动审查中" : "审查未完成")
                        : ["allow": "建议允许", "deny": "建议拒绝", "human": "转人工审批", "superseded": "审查已结束"][verdict] ?? "审查完成")
                        + " · " + review.payload["model"].string + " "
                        + (c.canRetryReview(item, flash: true) ? "旧版因次数上限转为人工审批。" : review.payload["reason"].string)
                ).font(.callout).textSelection(.enabled)
            }
            if let decision {
                Text(
                    (decision.payload["source"].string == "model" ? "自动审查" : "人工")
                        + (decision.payload["decision"].string == "allow" ? "已允许本次请求" : "已拒绝本次请求"))
            } else if pending && (!c.busy || reviewing) {
                HStack {
                    Button(reviewing ? "人工允许本次" : "仅本次允许") { decide("allow", pause) }.buttonStyle(.borderedProminent)
                    Button("拒绝") { decide("deny", pause) }
                    if !c.turn["host_owned"].bool && c.mode != "full" && (reviewing || c.mode == "manual") {
                        Button(reviewing ? "切到请求批准" : "切到帮我批准") {
                            Task {
                                guard c.isPending(item), c.turn["status_seq"].int == pause else { return }
                                await store.setMode(reviewing ? "manual" : "auto", c)
                            }
                        }
                    }
                }.disabled(c.actionPending)
                if !c.busy && !c.turn["host_owned"].bool && c.canRetryReview(item, flash: store.flashReview) {
                    Button("继续自动审查") { Task { await store.perform(.resume, c, ["turn": item.turn, "pause": pause]) } }
                }
            } else if matches.contains(where: { $0.payload["outcome"].string == "mode_recheck" }) {
                Text("已按新模式重新判断")
            }
        }.padding(13).background(.orange.opacity(0.08), in: RoundedRectangle(cornerRadius: 13))
            .overlay(RoundedRectangle(cornerRadius: 13).stroke(.orange.opacity(0.4)))
    }
    func decide(_ verdict: String, _ pause: Int) {
        Task {
            guard c.isPending(item), c.turn["status_seq"].int == pause else { return }
            await store.perform(
                .decide, c, ["turn": item.turn, "pause": pause, "request": item.id, "verdict": verdict])
        }
    }
}

struct PendingResolution: Identifiable {
    let id: String
    let title: String
    let actions: [String]

    static func read(from turn: JSON) -> [PendingResolution] {
        // A call ID may recur in another window. Only a receipt supplies the key and allowed actions.
        turn["resolutions"].array.compactMap { row in
            let id = row["id"].string
            guard !id.isEmpty else { return nil }
            let parts = [
                row["tool"].string, row["call"].string, row["path"].string,
                row["window"].isNull ? "" : "窗口 \(row["window"].int)",
            ]
            return PendingResolution(
                id: id,
                title: parts.filter { !$0.isEmpty }.joined(separator: " "),
                actions: row["actions"].array.map(\.string))
        }
    }

    static func accepts(_ choices: [String: String], in rows: [PendingResolution]) -> Bool {
        guard !choices.isEmpty else { return false }
        if choices.count > 1 && choices.values.contains("restore_original") { return false }
        return choices.allSatisfy { id, action in
            rows.contains { $0.id == id && $0.actions.contains(action) }
        }
    }
}

struct Recovery: View {
    @EnvironmentObject var store: Workbench
    @ObservedObject var c: Conversation
    @ViewState private var reconcile = false
    @ViewState private var choices: [String: String] = [:]
    var body: some View {
        let turn = c.turn
        let rows = PendingResolution.read(from: turn)
        let pause = turn["status_seq"].int
        HStack {
            Text(turn["reason"].string == "pricing_unavailable" ? "请先为原模型配置价格，再继续本轮。" : turn["reason"].string)
                .lineLimit(2).foregroundStyle(.secondary)
            Spacer()
            if !rows.isEmpty {
                Button("核对工具执行结果…") {
                    choices = [:]
                    reconcile = true
                }
            } else if turn["can_resume"].bool || !turn["ready"].array.isEmpty {
                Button("继续本轮") { resume(turn, [:]) }
            } else if let pending = turn["pending"].array.first {
                Button("查看审批") {
                    if let item = c.review.first(where: { $0.id == pending["seq"].int }) {
                        if c.visible.contains(where: { $0.id == item.id }) {
                            c.scrollTarget = item.id
                        } else {
                            c.inspector = true
                            c.detail = item
                        }
                    }
                }
            }
        }.disabled(c.actionPending || (c.busy && turn["reviewing"].isNull))
            .onChange(of: pause) { _ in reconcile = false }
            .sheet(isPresented: $reconcile) {
                VStack(alignment: .leading) {
                    Text("核对工具执行结果").font(.title2.bold())
                    Text("请先检查文件或工具现场，再确认实际结果。")
                    Form {
                        ForEach(rows) { row in
                            if row.actions.isEmpty {
                                LabeledContent(row.title, value: "请检查原工作区")
                            } else {
                                Picker(
                                    row.title,
                                    selection: Binding(
                                        get: { choices[row.id] ?? "" },
                                        set: { choices[row.id] = $0.isEmpty ? nil : $0 })
                                ) {
                                    Text("暂不处理").tag("")
                                    ForEach(row.actions, id: \.self) { action in
                                        Text(
                                            [
                                                "confirm_ok": "已执行成功", "confirm_failed": "执行失败",
                                                "keep_current": "保留当前状态，不重试", "restore_original": "恢复已核实的原文件",
                                            ][action] ?? action
                                        ).tag(action)
                                    }
                                }
                            }
                        }
                    }.formStyle(.grouped)
                    if choices.count > 1 && choices.values.contains("restore_original") {
                        Text("恢复原文件时请单独提交这一项。").foregroundStyle(.secondary)
                    }
                    HStack {
                        Button("取消") { reconcile = false }
                        Spacer()
                        if rows.contains(where: { !$0.actions.isEmpty }) {
                            Button("提交结果并继续") {
                                reconcile = false
                                resume(turn, ["resolutions": choices])
                            }.disabled(!PendingResolution.accepts(choices, in: rows))
                        }
                    }
                }.padding().frame(width: 525, height: 370)
            }
    }
    func resume(_ turn: JSON, _ extra: [String: Any]) {
        var fields = extra
        fields["turn"] = turn["id"].string
        fields["pause"] = turn["status_seq"].int
        fields["confirm"] = turn["status"].string == "interrupted"
        Task { await store.perform(.resume, c, fields) }
    }
}
