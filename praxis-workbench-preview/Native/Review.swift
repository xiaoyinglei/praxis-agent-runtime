import SwiftUI

struct UsageReport {
    struct Call: Identifiable {
        let id: Int
        let name: String
        let usage: Usage?
    }
    let calls: [Call]
    var reported: [Usage] { calls.compactMap(\.usage) }
    var cache: Int? {
        let known = reported.compactMap(\.cache)
        return known.isEmpty ? nil : known.reduce(0, +)
    }
    var ratio: Int? {
        let total = reported.filter { $0.cache != nil }.reduce(0) { $0 + $1.input }
        guard let cache, total > 0 else { return nil }
        return Int((100.0 * Double(cache) / Double(total)).rounded())
    }
    init(_ records: [Record], _ turn: String) {
        calls = records.filter { $0.turn == turn }.compactMap { item -> Call? in
            let p = item.payload
            let usage = Usage(p["usage"])
            let title: String
            switch item.kind {
            case "model_attempt" where p["outcome"].string == "failed": title = "请求失败 · " + p["kind"].string
            case "model_response":
                var parts: [String] = []
                if p["reasoning_present"].bool { parts.append("推理") }
                if p["has_text"].bool { parts.append("回复") }
                if p["tool_call_count"].int > 0 { parts.append("\(p["tool_call_count"].int) 个工具调用") }
                title = parts.isEmpty ? "模型调用" : parts.joined(separator: " · ")
            case "summary": title = "上下文整理"
            case "approval_review" where p["phase"].string == "finished" && (usage != nil || !p["model"].isNull):
                title = "审批审查 #\(p["request_seq"].int) · " + p["model"].string
            default: return nil
            }
            return Call(id: item.id, name: title, usage: usage)
        }
    }
    var summary: String {
        let all = reported
        guard !all.isEmpty else { return "未报告模型用量" }
        var parts = ["输入 \(all.reduce(0) { $0 + $1.input })", "输出 \(all.reduce(0) { $0 + $1.output })"]
        if let cache {
            parts.append(
                "缓存 \(cache)" + (ratio.map { "（\($0)%）" } ?? "")
                    + (all.compactMap(\.cache).count < calls.count ? " · 部分" : ""))
        }
        if all.count < calls.count { parts.append("用量不完整") }
        if all.contains(where: \.estimated) { parts.append("含估算") }
        return parts.joined(separator: "  ")
    }
}
struct UsageSummary: View {
    @ObservedObject var c: Conversation
    let turn: String
    var terminal: Record? = nil
    var body: some View {
        let current = turn == c.turn["id"].string && (terminal == nil || terminal?.id == c.turn["status_seq"].int)
        let records = current ? c.review : c.records.filter { $0.turn == turn && $0.id <= (terminal?.id ?? Int.max) }
        let first = records.first { ["user_message", "operator_request"].contains($0.kind) }
        if current || first != nil {
            let start = current ? c.turn["started_at"].double : first?.time.timeIntervalSince1970 ?? 0
            let end = terminal?.time.timeIntervalSince1970 ?? 0
            let elapsed = current ? c.elapsed() : (end >= start && start > 0 ? Int(end - start) : nil)
            Text(UsageReport(records, turn).summary + (elapsed.map { "  ·  \($0) 秒" } ?? ""))
                .font(.caption).foregroundStyle(.secondary).monospacedDigit().textSelection(.enabled)
        }
    }
}

struct Inspector: View {
    @EnvironmentObject var store: Workbench
    @ObservedObject var c: Conversation
    var body: some View {
        VStack(spacing: 10) {
            HStack {
                if c.detail != nil {
                    Button {
                        c.detail = nil
                    } label: {
                        Label("返回", systemImage: "chevron.left")
                    }.buttonStyle(.link)
                } else {
                    Text("检查台").font(.headline)
                }
                Spacer()
                Button {
                    c.inspector = false
                    store.save()
                } label: {
                    Image(systemName: "sidebar.right")
                }
                .buttonStyle(.borderless).help("收起检查台")
            }
            Picker("检查台", selection: Binding(get: { c.tab }, set: { store.inspect($0) })) {
                ForEach(ReviewTab.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }.pickerStyle(.segmented).labelsHidden()
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    if let item = c.detail {
                        EvidenceDetail(c: c, item: item).id(item.id)
                    } else {
                        switch c.tab {
                        case .overview: overview
                        case .changes: Changes(c: c)
                        case .usage: usage
                        }
                    }
                }.padding(.vertical, 6).frame(maxWidth: .infinity, alignment: .leading)
            }.id(c.tab.rawValue + String(c.detail?.id ?? 0))
        }.padding(14).background(Color(nsColor: .windowBackgroundColor))
    }
    @ViewBuilder private var overview: some View {
        let steps = c.plan["steps"].array
        Label("执行计划", systemImage: "checklist").font(.headline)
        if steps.isEmpty { Text("智能体提交计划后会显示在这里。").foregroundStyle(.secondary) }
        ForEach(steps.indices, id: \.self) { i in
            let step = steps[i]
            let status = step["status"].string
            Label(
                step["step"].string,
                systemImage: status == "completed"
                    ? "checkmark.circle.fill" : status == "in_progress" ? "circle.dotted" : "circle"
            )
            .foregroundStyle(status == "completed" ? Color.green : status == "in_progress" ? .accentColor : .secondary)
        }
        if let verdict = c.turn["verification"].raw as? String, verdict != "not_requested" {
            Divider()
            let label = ["passed": "通过", "failed": "未通过", "pending": "待验证"][verdict] ?? verdict
            Label("版本验收 · " + label, systemImage: verdict == "passed" ? "checkmark.seal" : "exclamationmark.circle")
                .font(.headline)
            if let version = c.turn["verification_version"].raw as? String {
                Text(version).font(.caption.monospaced()).textSelection(.enabled)
            }
            let details = c.turn["verification_checks"].array + c.turn["verification_proof_ids"].array
            if !details.isEmpty { Text(details.map(\.string).joined(separator: "\n")).textSelection(.enabled) }
        }
        Divider()
        Label("工具与网页证据", systemImage: "tray.full").font(.headline)
        let evidence = c.review.filter { $0.kind == "tool_result" || $0.kind == "approval_request" }
        if evidence.isEmpty { Text("本轮暂无工具结果。").foregroundStyle(.secondary) }
        ForEach(evidence) { item in EvidenceLink(c: c, item: item) }
        if !c.turn.isNull {
            Divider()
            UsageSummary(c: c, turn: c.turn["id"].string)
        }
    }
    @ViewBuilder private var usage: some View {
        let turn = c.turn["id"].string
        let report = UsageReport(c.review, turn)
        if c.running || !c.turn["pending"].array.isEmpty { LiveProgress(c: c) }
        Text("本轮累计 · \(report.calls.count) 次").font(.headline)
        UsageSummary(c: c, turn: turn)
        ForEach(report.calls) { call in
            Divider()
            Text("#\(call.id) · " + call.name).bold()
            if let u = call.usage {
                Text("输入 \(u.input)  ·  输出 \(u.output)  ·  总量 \(u.input + u.output)")
                Text(u.sourceLabel(model: c.turn["model"].string) + " · 缓存 " + (u.cache.map(String.init) ?? "未报告"))
                    .foregroundStyle(.secondary)
            } else {
                Text("用量未提供").foregroundStyle(.secondary)
            }
        }
    }
}

private struct EvidenceDetail: View {
    @EnvironmentObject var store: Workbench
    @ObservedObject var c: Conversation
    let item: Record
    @ViewState private var artifact = ""
    var body: some View {
        let p = item.payload
        if let result = item.verificationTitle { Text(result).bold().textSelection(.enabled) }
        let meta = p["evidence"]
        let call = c.review.first {
            $0.kind == "tool_dispatch" && $0.turn == item.turn && $0.identity == p["dispatch_id"].string
                && $0.payload["declaration_seq"].int == p["declaration_seq"].int
        }
        let args = p["input"].isNull ? call?.payload["input"] ?? JSON() : p["input"]
        Text(item.title + " · #\(item.id)").font(.headline)
        Text(item.turn + " · " + item.time.formatted()).font(.caption).textSelection(.enabled)
        if item.kind == "approval_request" { ApprovalCard(c: c, item: item) }
        Group {
            if c.isPending(item) { Text("暂停序号 #\(c.turn["status_seq"].int)") }
            if let digest = p["input_hash"].raw as? String { Text("参数摘要 " + digest) }
            if let status = p["status"].raw as? String { Text("工具状态 " + status) }
            if item.check.isEmpty, let code = meta["exit_code"].raw as? Int { Text("退出码 \(code)") }
            if let version = meta["version"].raw as? String { Text("验证版本 " + version) }
            if let error = p["error"]["message"].raw as? String { Text(error).foregroundStyle(.red) }
        }.font(.callout).textSelection(.enabled)
        let target = meta["final_url"].raw as? String ?? meta["url"].raw as? String ?? args["url"].string
        if let url = URL(string: target),
            ["https", "http"].contains(url.scheme?.lowercased() ?? ""), url.host != nil
        {
            Link(url.absoluteString, destination: url)
        }
        if !args.isNull { CodeBlock(label: "请求参数", text: args.pretty) }
        if let output = p.object["output"] {
            CodeBlock(label: "工具输出", text: output.raw as? String ?? output.pretty)
        }
        if !meta["artifact_digest"].isNull || !meta["log_digest"].isNull {
            Button("读取完整工件或检查日志") {
                Task {
                    do { artifact = try await store.call(.artifact, c, ["seq": item.id])["text"].string } catch {
                        artifact = error.localizedDescription
                    }
                }
            }
            if !artifact.isEmpty { CodeBlock(label: "工件", text: artifact) }
        }
        DisclosureGroup("原始记录") { CodeBlock(label: "Item", text: p.pretty) }
        if c.visible.contains(where: { $0.id == item.id }) {
            Button("定位到时间线") {
                c.following = false
                c.scrollTarget = item.id
                c.inspector = false
            }
        }
    }
}

private struct Changes: View {
    @EnvironmentObject var store: Workbench
    @ObservedObject var c: Conversation
    @ViewState private var workspace = false
    @ViewState private var result = JSON()
    @ViewState private var error = ""
    @ViewState private var file: Int?
    @ViewState private var generation = UUID()
    var turn: String { c.selectedReview ?? c.reviewTurn }
    var body: some View {
        Picker("范围", selection: $workspace) {
            Text("本轮快照").tag(false)
            Text("工作区").tag(true)
        }.pickerStyle(.segmented).labelsHidden()
        HStack {
            if file != nil { Button("返回文件列表") { file = nil } }
            Spacer()
            Button("刷新") { generation = UUID() }
        }.task(id: "\(workspace)-\(turn)-\(generation)-\(c.turn["status_seq"].int)") {
            file = nil
            error = ""
            result = JSON()
            if !workspace && turn.isEmpty {
                error = "轮次结束后可审查快照。"
                return
            }
            do {
                let next = try await store.call(workspace ? .diff : .turnDiff, c, workspace ? [:] : ["turn": turn])
                if !Task.isCancelled { result = next }
            } catch { if !Task.isCancelled { self.error = error.localizedDescription } }
        }
        if !error.isEmpty {
            Text(error).foregroundStyle(.secondary).textSelection(.enabled)
        } else if result.isNull {
            ProgressView()
        } else if let index = file, result["files"].array.indices.contains(index) {
            patch(result["files"].array[index])
        } else {
            files
        }
    }
    @ViewBuilder var files: some View {
        let items = result["files"].array
        if workspace {
            Text("HEAD \(result["head"].string.prefix(10)) · 共 \(result["total"].int) 个文件")
            if result["total"].int > items.count { Text("仅显示前 \(items.count) 个文件。").foregroundStyle(.secondary) }
        } else {
            Text("轮次 " + turn).font(.caption).textSelection(.enabled)
            if result["partial"].bool { Text("快照仅覆盖部分变更。").foregroundStyle(.orange) }
            if result["unsupported"].int > 0 { Text("有无法保存的文件，快照不可用于检查。").foregroundStyle(.orange) }
            if let matches = result["workspace_matches_verification"].raw as? Bool {
                Text(matches ? "工作区与验收版本一致" : "工作区与验收版本已不同")
            }
            if let snapshot = result["snapshot"].raw as? String {
                Text("快照 " + snapshot.prefix(12)).font(.caption.monospaced())
                Text(
                    result["configured_checks"].array.isEmpty
                        ? "可在 .praxis/delivery_checks.json 登记检查。"
                        : "检查将在此快照的隔离副本中运行。"
                ).font(.caption).foregroundStyle(.secondary)
                ForEach(result["configured_checks"].array.map(\.string), id: \.self) { name in
                    Button("运行检查 · " + name) {
                        let source = result["turn"].string
                        Task {
                            await store.perform(.verify, c, ["turn": source, "checkpoint": snapshot, "check": name])
                        }
                    }.disabled(c.blocked || result["unsupported"].int > 0)
                }
            }
            ForEach(result["checks"].array.map(Record.init)) { EvidenceLink(c: c, item: $0) }
        }
        if items.isEmpty { Text("暂无文件变更").foregroundStyle(.secondary) }
        ForEach(items.indices, id: \.self) { index in
            Button {
                file = index
            } label: {
                Label(items[index]["path"].string, systemImage: "doc.text").multilineTextAlignment(.leading)
            }.buttonStyle(.link)
        }
    }
    @ViewBuilder func patch(_ entry: JSON) -> some View {
        let path = entry["path"].string
        let text = entry["patch"].string
        Text(path).bold().textSelection(.enabled)
        if !workspace {
            if entry["before_mode"].isNull {
                Text("新增")
            } else if entry["after_mode"].isNull {
                Text("删除")
            } else if entry["before_mode"].int != entry["after_mode"].int {
                Text(String(entry["before_mode"].int, radix: 8) + " → " + String(entry["after_mode"].int, radix: 8))
            }
        }
        if entry["limited"].bool { Text("文件类型或大小超出预览范围。") }
        if !text.isEmpty {
            CopyButton(text: text)
            let parts = hunks(text)
            let pieces = parts.isEmpty || workspace ? [text] : parts
            ForEach(pieces.indices, id: \.self) { i in
                if !workspace && !parts.isEmpty && !result["snapshot"].isNull {
                    Button("请 Agent 修改此处") {
                        store.insert(
                            c,
                            "请修改以下代码。\n文件 \(path)\n审阅快照 \(result["snapshot"].string.prefix(10))\n\n\(pieces[i])\n\n修改要求\n"
                        )
                    }
                }
                ScrollView(.horizontal) {
                    Text(diff(pieces[i])).font(.system(size: 12, design: .monospaced)).fixedSize().textSelection(
                        .enabled)
                }
            }
        }
    }
    func diff(_ text: String) -> AttributedString {
        var result = AttributedString()
        for line in text.components(separatedBy: "\n") {
            var row = AttributedString(line + "\n")
            if line.hasPrefix("+") { row.foregroundColor = .green }
            if line.hasPrefix("-") { row.foregroundColor = .red }
            if line.hasPrefix("@@") { row.foregroundColor = .blue }
            result += row
        }
        return result
    }
}
