import SwiftUI

private struct PositionKey: PreferenceKey {
    static var defaultValue: [Int: CGRect] = [:]
    static func reduce(value: inout [Int: CGRect], nextValue: () -> [Int: CGRect]) {
        value.merge(nextValue(), uniquingKeysWith: { _, latest in latest })
    }
}

// Only user scrolling should suspend follow mode. Growing streamed content and
// opening the inspector both move the last row without a user scroll.
private struct ScrollIntent: NSViewRepresentable {
    let conversation: Conversation
    final class Probe: NSView {
        weak var conversation: Conversation?
        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            let center = NotificationCenter.default
            center.removeObserver(self)
            guard window != nil, let scroll = enclosingScrollView else { return }
            for event in [NSScrollView.didLiveScrollNotification, NSScrollView.didEndLiveScrollNotification] {
                center.addObserver(self, selector: #selector(scrolled(_:)), name: event, object: scroll)
            }
        }
        @objc private func scrolled(_ notification: Notification) {
            guard let scroll = notification.object as? NSScrollView, let document = scroll.documentView,
                let conversation
            else { return }
            let nearEnd = document.bounds.maxY - scroll.documentVisibleRect.maxY <= 35
            if nearEnd != conversation.following { conversation.following = nearEnd }
            if nearEnd && conversation.unread { conversation.unread = false }
        }
    }
    func makeNSView(context: Context) -> Probe { Probe() }
    func updateNSView(_ view: Probe, context: Context) { view.conversation = conversation }
}

struct Transcript: View {
    @EnvironmentObject var store: Workbench
    @ObservedObject var c: Conversation
    @ViewState private var initial = true
    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Label(c.statusText, systemImage: c.running ? "waveform" : "circle.fill").lineLimit(1)
                if let w = store.workspace, !w.branch.isEmpty {
                    Button {
                        store.preferences("git")
                    } label: {
                        Label(w.branch, systemImage: "arrow.triangle.branch").lineLimit(1).truncationMode(.middle)
                    }.buttonStyle(.plain).help("打开 Git 与 GitHub")
                }
                if let step = c.plan["steps"].array.first(where: { $0["status"].string == "in_progress" }) {
                    Button(step["step"].string) { store.inspect(.overview) }.buttonStyle(.link).lineLimit(1)
                }
                Spacer()
                if c.hasOlder {
                    Button("较早消息") { Task { await store.loadOlder(c) } }.buttonStyle(.borderless)
                } else if c.visible.count > 4 {
                    Button("回到开头") {
                        c.following = false
                        c.scrollTarget = c.visible.first?.id
                    }.buttonStyle(.borderless)
                }
            }.font(.caption).foregroundStyle(.secondary).padding(.horizontal, 20).frame(height: 32)
            if c.running || !c.turn["pending"].array.isEmpty { LiveProgress(c: c).padding(.horizontal, 20) }
            if !c.loaded {
                ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if c.visible.isEmpty && c.preview.isEmpty && !c.running {
                suggestions
            } else {
                history
            }
        }
    }
    private var suggestions: some View {
        VStack(spacing: 13) {
            AppMark()
            Text("想在这个项目里做什么？").font(.title2.bold())
            Text("写下任务，或选择一个示例作为草稿。").foregroundStyle(.secondary)
            ViewThatFits {
                HStack { examples }.fixedSize()
                VStack { examples }
            }.padding(.top, 6)
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }
    @ViewBuilder var examples: some View {
        Button {
            store.insert(c, "请阅读项目结构和 README，说明主要模块和运行方式。先不要修改文件。")
        } label: {
            Label("了解项目", systemImage: "folder")
        }
        Button {
            store.insert(c, "请审查当前 Git 变更，按影响列出潜在问题和验证建议。先不要修改文件。")
        } label: {
            Label("审查变更", systemImage: "arrow.triangle.branch")
        }
        Button {
            store.insert(c, "请分析项目测试覆盖，列出最值得补充的测试和验证步骤。先不要修改文件。")
        } label: {
            Label("制定测试计划", systemImage: "list.bullet.clipboard")
        }
    }
    var history: some View {
        GeometryReader { viewport in
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 15) {
                        ForEach(c.visible) { item in
                            TimelineEntry(c: c, item: item)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(position(item.id)).id(item.id)
                        }
                        if !c.preview.isEmpty {
                            Text(verbatim: c.preview).font(.system(size: 14)).lineSpacing(4).textSelection(.enabled)
                        }
                        Color.clear.frame(height: 1).id(-1)
                    }.frame(maxWidth: 790).padding(.horizontal, 22).padding(.vertical, 10).frame(maxWidth: .infinity)
                        .background(ScrollIntent(conversation: c))
                }
                .coordinateSpace(name: "transcript")
                .onAppear {
                    let anchor = c.following ? nil : c.anchor
                    DispatchQueue.main.async {
                        proxy.scrollTo(anchor ?? -1, anchor: anchor == nil ? .bottom : .top)
                        initial = false
                    }
                }
                .onPreferenceChange(PositionKey.self) { positions in
                    guard !initial else { return }
                    let height = viewport.size.height
                    if let first = positions.filter({ $0.key > 0 && $0.value.maxY > 0 && $0.value.minY < height }).keys
                        .min(),
                        c.anchor != first
                    {
                        c.anchor = first
                        store.saveSoon()
                    }
                }
                .onChange(of: viewport.size) { _ in
                    if c.following {
                        DispatchQueue.main.async { if c.following { proxy.scrollTo(-1, anchor: .bottom) } }
                    }
                }
                .onChange(of: c.visible.last?.id) { _ in if c.following { proxy.scrollTo(-1, anchor: .bottom) } }
                .onChange(of: c.preview.count) { _ in if c.following { proxy.scrollTo(-1, anchor: .bottom) } }
                .onChange(of: c.scrollTarget) { target in
                    if let target {
                        proxy.scrollTo(target, anchor: .top)
                        c.scrollTarget = nil
                    }
                }
                .overlay(alignment: .bottom) {
                    if !c.following || c.unread {
                        Button(c.unread ? "有新输出 · 回到最新" : "回到最新") {
                            c.following = true
                            c.unread = false
                            proxy.scrollTo(-1, anchor: .bottom)
                        }.buttonStyle(.borderedProminent).padding(8)
                    }
                }
            }
        }
    }
    func position(_ id: Int) -> some View {
        GeometryReader { g in
            Color.clear.preference(key: PositionKey.self, value: [id: g.frame(in: .named("transcript"))])
        }
    }
}

struct LiveProgress: View {
    @ObservedObject var c: Conversation
    var body: some View {
        HStack {
            if c.running { ProgressView().controlSize(.small) }
            Text(c.progressTitle)
            Spacer()
            if let usage = c.liveUsage {
                Text("输入 \(usage.input) · 输出 \(usage.output) · " + usage.sourceLabel(model: c.turn["model"].string))
            }
            if let start = c.progressStart {
                if c.running {
                    Text(start, style: .timer).fixedSize()
                } else if let seconds = c.elapsed() {
                    Text("\(seconds) 秒")
                }
            }
        }.font(.caption).monospacedDigit().foregroundStyle(.secondary)
    }
}

private struct TimelineEntry: View {
    @EnvironmentObject var store: Workbench
    @ObservedObject var c: Conversation
    let item: Record
    var body: some View {
        switch item.kind {
        case "user_message", "steering", "model_response":
            let user = item.kind != "model_response"
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Image(systemName: user ? "person.crop.circle" : "viewfinder").foregroundStyle(.tint)
                    Text(user ? (store.profileName.isEmpty ? "你" : store.profileName) : "Praxis").bold()
                    Text(item.time, style: .time).foregroundStyle(.secondary).font(.caption)
                    Spacer()
                    CopyButton(text: item.text)
                }
                if user {
                    VStack(alignment: .leading) {
                        Text(verbatim: item.text).font(.system(size: 14)).lineSpacing(4).textSelection(.enabled)
                        ForEach(item.payload["attachments"].array.indices, id: \.self) { i in
                            Label(item.payload["attachments"].array[i]["name"].string, systemImage: "paperclip")
                        }
                    }.padding(11).background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 12))
                } else {
                    MarkdownMessage(item: item)
                }
            }
        case "approval_request": ApprovalCard(c: c, item: item)
        case "turn_status":
            let state = item.payload["to"].string
            let check = c.records.contains { $0.turn == item.turn && $0.kind == "operator_request" }
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Label(
                        [
                            "completed": check ? "检查已完成" : "轮次已完成", "failed": "执行失败", "cancelled": "已取消",
                            "interrupted": "已中断",
                        ][state] ?? state,
                        systemImage: state == "completed" ? "checkmark.circle.fill" : "exclamationmark.circle"
                    )
                    .foregroundStyle(state == "completed" ? Color.green : .orange)
                    Spacer()
                    if !check && state != "interrupted" {
                        Button("审查文件变更") { store.inspect(.changes, turn: item.turn) }.buttonStyle(.link)
                    }
                }
                if !item.payload["reason"].string.isEmpty && item.payload["reason"].string != "model_finished" {
                    Text(item.payload["reason"].string).textSelection(.enabled)
                }
                if !check { UsageSummary(c: c, turn: item.turn, terminal: item) }
            }.font(.callout).padding(10).background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 10))
        default:
            EvidenceLink(c: c, item: item)
            if item.errorCode == "web_search_unconfigured" {
                Button("配置网页搜索") { store.preferences("search") }
            }
        }
    }
}

struct EvidenceLink: View {
    @ObservedObject var c: Conversation
    let item: Record
    var body: some View {
        Button {
            c.detail = item
            c.inspector = true
        } label: {
            HStack {
                Image(systemName: item.tool.hasPrefix("web_") ? "globe" : "terminal")
                Text(item.verificationTitle ?? item.title).lineLimit(item.check.isEmpty ? 1 : nil)
                Text("#\(item.id)").foregroundStyle(.secondary)
                Spacer()
                if item.kind == "tool_dispatch" { Text("执行中") }
                if item.check.isEmpty {
                    Text(item.payload["status"].string).foregroundStyle(
                        item.payload["status"].string == "error" ? Color.red : .secondary)
                }
                Image(systemName: "chevron.right").font(.caption)
            }.padding(8).background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 8))
        }.buttonStyle(.plain)
    }
}
