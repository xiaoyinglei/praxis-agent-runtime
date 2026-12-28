import SwiftUI

private final class InputView: NSTextView {
    var sendTask: () -> Void = {}
    var dropFiles: (NSPasteboard) -> Bool = { _ in false }
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        if event.modifierFlags.intersection(.deviceIndependentFlagsMask).contains(.command),
            [36, 76].contains(event.keyCode), !hasMarkedText()
        {
            sendTask()
            return true
        }
        return super.performKeyEquivalent(with: event)
    }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        dropFiles(sender.draggingPasteboard) || super.performDragOperation(sender)
    }
}

private struct TaskEditor: NSViewRepresentable {
    let store: Workbench
    @ObservedObject var c: Conversation
    @MainActor final class Coordinator: NSObject, NSTextViewDelegate {
        let parent: TaskEditor
        var updating = false
        var focus: UUID?
        init(_ parent: TaskEditor) { self.parent = parent }
        func textDidChange(_ note: Notification) {
            guard !updating, let view = note.object as? NSTextView, !view.hasMarkedText() else { return }
            parent.store.edit(parent.c, view.string)
            parent.c.selection = view.selectedRange()
        }
        func textViewDidChangeSelection(_ notification: Notification) {
            guard !updating, let view = notification.object as? NSTextView, !view.hasMarkedText() else { return }
            parent.c.selection = view.selectedRange()
            parent.store.saveSoon()
        }
    }
    func makeCoordinator() -> Coordinator { Coordinator(self) }
    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.drawsBackground = false
        let view = InputView(frame: scroll.bounds)
        view.isRichText = false
        view.isAutomaticQuoteSubstitutionEnabled = false
        view.isAutomaticDashSubstitutionEnabled = false
        view.isAutomaticTextReplacementEnabled = false
        view.isContinuousSpellCheckingEnabled = false
        view.allowsUndo = true
        view.font = .systemFont(ofSize: 14)
        view.drawsBackground = false
        view.textContainerInset = NSSize(width: 3, height: 4)
        view.autoresizingMask = .width
        view.isVerticallyResizable = true
        view.textContainer?.widthTracksTextView = true
        view.setAccessibilityLabel("任务或后续消息")
        view.delegate = context.coordinator
        view.sendTask = { Task { await store.submit(c) } }
        view.dropFiles = { store.drop($0) }
        view.registerForDraggedTypes([.fileURL] + NSFilePromiseReceiver.readableDraggedTypes.map { .init($0) })
        scroll.documentView = view
        return scroll
    }
    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let view = scroll.documentView as? InputView else { return }
        let coord = context.coordinator
        if !view.hasMarkedText() && view.string != c.draft {
            coord.updating = true
            view.string = c.draft
            view.setSelectedRange(c.clampedSelection)
            view.scroll(NSPoint(x: 0, y: c.editorScroll))
            view.scrollRangeToVisible(c.clampedSelection)
            coord.updating = false
        }
        if coord.focus != c.focus {
            coord.focus = c.focus
            DispatchQueue.main.async { [weak view] in
                guard let view, store.current === c, !store.guide else { return }
                view.window?.makeFirstResponder(view)
            }
        }
    }
    static func dismantleNSView(_ scroll: NSScrollView, coordinator: Coordinator) {
        coordinator.parent.c.editorScroll = scroll.contentView.bounds.origin.y
        (scroll.documentView as? NSTextView)?.delegate = nil
    }
}

struct Composer: View {
    @EnvironmentObject var store: Workbench
    @ObservedObject var c: Conversation
    private var background: Bool { store.workspace?.background == true }
    private var levels: [String] { store.selectedModel(c)?["efforts"].array.map(\.string) ?? [] }
    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            if !c.message.isEmpty {
                HStack {
                    Text(c.message).lineLimit(4).textSelection(.enabled).foregroundStyle(.red)
                    Spacer()
                    Button("关闭") { c.message = "" }.buttonStyle(.link)
                }
            }
            if c.conflict {
                HStack {
                    Text("内核草稿已更新").foregroundStyle(.orange)
                    Button("保留此窗口草稿") {
                        c.conflict = false
                        store.edit(c, c.draft)
                    }
                    Button("载入内核草稿") {
                        c.conflict = false
                        c.dirty = false
                        c.loaded = false
                        Task { await store.refresh(c) }
                    }
                }
            }
            if c.status == "paused" || c.status == "interrupted" { Recovery(c: c) }
            VStack(alignment: .leading, spacing: 5) {
                if !c.attachments.isEmpty || c.skill != nil || c.shareBrowser { chips }
                TaskEditor(store: store, c: c)
                    .frame(height: min(138, CGFloat(2 + min(4, c.draft.filter { $0 == "\n" }.count)) * 19 + 10))
                    .overlay(alignment: .topLeading) {
                        if c.draft.isEmpty {
                            Text("输入任务，或拖入文件和图片…").font(.system(size: 14)).foregroundStyle(.tertiary)
                                .padding(.top, 4).padding(.leading, 8).allowsHitTesting(false)
                        }
                    }
                ViewThatFits(in: .horizontal) {
                    HStack {
                        actions
                        modelMenu
                        Spacer()
                        send
                    }
                    VStack {
                        HStack {
                            actions
                            Spacer()
                            send
                        }
                        HStack {
                            modelMenu
                            Spacer()
                        }
                    }
                }
            }
            .padding(10).background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 17))
            .overlay(RoundedRectangle(cornerRadius: 17).stroke(.quaternary)).shadow(
                color: .black.opacity(0.06), radius: 7, y: 2)
            HStack {
                if c.importing {
                    ProgressView().controlSize(.small)
                    Text("正在导入附件…")
                } else if background && c.mode == "full" {
                    Text("后台任务不支持完全访问。")
                    Button("切回前台") { store.setBackground(false) }.buttonStyle(.link)
                } else if background {
                    Text("后台任务使用宿主模型和工作区权限。")
                } else if store.selectedModel(c)?["available"].bool != true {
                    Text(store.modelError.isEmpty ? "需要可用模型才能发送。" : store.modelError)
                    Button("配置模型…") { store.preferences("models") }.buttonStyle(.link)
                } else if c.blocked {
                    Text("可以继续编辑草稿。模型设置将在下一轮生效。")
                } else {
                    Text(
                        ["manual": "访问工作区外或联网前请求批准。", "auto": "依照工作区规则执行，必要时请求批准。", "full": "完全访问已开启，仍受系统与已配置规则限制。"][
                            c.mode] ?? "")
                }
                Spacer()
                Text("⌘ ↩ 发送")
            }.font(.caption).foregroundStyle(.secondary).padding(.horizontal, 6)
        }.frame(maxWidth: 790).padding(.horizontal, 18).padding(.vertical, 10)
    }
    private var actions: some View {
        HStack(spacing: 9) {
            Button {
                store.chooseFiles(c)
            } label: {
                Image(systemName: "plus.circle").font(.title3)
            }
            .help("添加文件或图片").disabled(!c.loaded || c.importing || c.attachments.count >= 4)
            Button("Skill") { store.preferences("skills") }.disabled(!c.loaded)
            Picker("审批", selection: Binding(get: { c.mode }, set: { value in Task { await store.setMode(value, c) } }))
            {
                Text("请求批准").tag("manual")
                Text("帮我批准").tag("auto")
                Text("完全访问权限").tag("full").disabled(c.blocked || background)
            }.labelsHidden().fixedSize().disabled(
                (background && c.mode != "full") || (c.blocked && c.turn["host_owned"].bool) || c.previousMode != nil
                    || c.blocked && c.mode == "full")
        }.buttonStyle(.borderless).fixedSize()
    }
    private var modelMenu: some View {
        let effort = store.effort(c)
        let selected = store.selectedModel(c)
        let label = selected?["label"].string ?? "选择模型"
        return HStack(spacing: 7) {
            ContextRing(
                c: c, model: background ? store.models.first { $0["id"].string == c.turn["model"].string } : selected)
            Menu {
                if levels.isEmpty {
                    Text("推理强度 · 模型默认（不可调）")
                } else {
                    Section("推理强度") {
                        ForEach(levels, id: \.self) { value in
                            Button {
                                c.effort = value
                                store.effortChoice = value
                                store.save()
                            } label: {
                                if value == effort {
                                    Label(effortLabel(value), systemImage: "checkmark")
                                } else {
                                    Text(effortLabel(value))
                                }
                            }
                        }
                    }
                }
                Section("模型") {
                    ForEach(store.models, id: \.modelKey) { option in
                        let title = option["label"].string
                        Button {
                            store.modelChoice = option.modelKey
                            c.model = option.modelKey
                            c.effort = store.effort(c)
                            store.save()
                        } label: {
                            if selected?.modelKey == option.modelKey {
                                Label(title, systemImage: "checkmark")
                            } else {
                                Text(option["available"].bool ? title : title + " · " + option["reason"].string)
                            }
                        }.disabled(!option["available"].bool)
                    }
                }
                Divider()
                Button("管理模型…") { store.preferences("models") }
            } label: {
                // NSMenu takes the first text as its title. Keep the two values together.
                Text(background ? "宿主模型" : label + (effort.isEmpty ? "" : " · " + effortLabel(effort)))
                    .lineLimit(1).truncationMode(.middle)
            }.menuStyle(.borderlessButton).fixedSize().disabled(background)
                .help("模型与推理强度")
        }
    }
    private var send: some View {
        HStack {
            if c.status == "running" || !c.turn["reviewing"].isNull {
                Button {
                    Task { await store.perform(.cancel, c, ["turn": c.turn["id"].string]) }
                } label: {
                    Image(systemName: "stop.circle.fill").font(.title)
                }.help("取消执行")
            } else {
                Button {
                    Task { await store.submit(c) }
                } label: {
                    Image(systemName: "arrow.up.circle.fill").font(.system(size: 29))
                }.disabled(!store.canSubmit(c)).help("发送 ⌘↩")
            }
        }.buttonStyle(.borderless).fixedSize()
    }
    private var chips: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack {
                ForEach(c.attachments.indices, id: \.self) { i in
                    let name = c.attachments[i]["name"].string
                    Button {
                        Task {
                            do { try await store.writeDraft(c, .detach, ["index": i]) } catch {
                                c.message = error.localizedDescription
                            }
                        }
                    } label: {
                        Label(name, systemImage: "xmark.circle")
                    }
                }
                if let skill = c.skill {
                    Button("×  " + skill) {
                        Task {
                            do { try await store.setSkill(nil) } catch { c.message = error.localizedDescription }
                        }
                    }
                }
                if c.shareBrowser {
                    Button("×  共享 Chrome 标签页") {
                        Task {
                            do { try await store.setBrowser(false) } catch { c.message = error.localizedDescription }
                        }
                    }
                }
            }.controlSize(.small).disabled(c.writing || c.importing)
        }
    }
}
extension JSON { var modelKey: String { self["id"].string } }

func effortLabel(_ value: String) -> String {
    ["none": "关闭", "low": "低", "medium": "中", "high": "高", "max": "最高", "xhigh": "超高"][value] ?? value
}

struct ContextUsage {
    let used: Int?
    let capacity: Int
    let source: String
    let limit: Int
    var percent: Double? {
        guard let used, capacity > 0 else { return nil }
        return Double(used) / Double(capacity)
    }
    var caption: String {
        guard let percent else { return "—" }
        if percent > 0 && percent < 0.01 { return "<1%" }
        return "\(Int((percent*100).rounded(.down)))%"
    }
    @MainActor init(_ c: Conversation, model: JSON?) {
        capacity = model?["context_tokens"].int ?? 0
        limit = model?["compact_tokens"].raw as? Int ?? model?["default_compact_tokens"].int ?? 0
        let latest = c.records.last(where: { $0.kind == "model_response" || $0.kind == "summary" })
        let row = c.review.last(where: { $0.kind == "model_response" || $0.kind == "summary" })
        let item = (row?.id ?? -1) >= (latest?.id ?? -1) ? row : latest
        if let usage = c.liveUsage {
            used = usage.input
            source = "当前请求输入 · " + usage.sourceLabel(model: c.turn["model"].string)
        } else if let item, item.kind == "model_response" {
            let p = item.payload
            if let usage = Usage(p["usage"]) {
                used = usage.input
                source = "最近一次请求输入 · " + usage.sourceLabel(model: c.turn["model"].string)
            } else {
                used = p["input_estimate"].raw as? Int ?? p["request_basis"]["input_estimate"].raw as? Int
                source = used == nil ? "未报告输入量" : "最近一次请求输入 · 本地估算"
            }
        } else {
            used = c.records.isEmpty && c.loaded ? 0 : nil
            source = item?.kind == "summary" ? "上下文已压缩，等待下次请求" : "等待首次请求"
        }
    }
}

private struct ContextRing: View {
    @ObservedObject var c: Conversation
    let model: JSON?
    @ViewState private var open = false
    var body: some View {
        let info = ContextUsage(c, model: model)
        let fraction = info.percent ?? 0
        let amount =
            (info.used?.formatted() ?? "—") + " / " + (info.capacity > 0 ? info.capacity.formatted() : "—") + " tokens"
        Button {
            open.toggle()
        } label: {
            HStack(spacing: 4) {
                ZStack {
                    Circle().stroke(.quaternary, lineWidth: 3)
                    Circle().trim(from: 0, to: min(fraction, 1)).stroke(
                        fraction > 0.9 ? Color.orange : Color.accentColor,
                        style: StrokeStyle(lineWidth: 3, lineCap: .round)
                    ).rotationEffect(.degrees(-90))
                }.frame(width: 14, height: 14)
                Text(info.caption).font(.caption.monospacedDigit())
            }.contentShape(Rectangle())
        }.buttonStyle(.plain).fixedSize().help("上下文窗口 · " + amount).accessibilityLabel("上下文窗口 " + info.caption)
            .popover(isPresented: $open, arrowEdge: .top) {
                VStack(alignment: .leading, spacing: 10) {
                    Text("上下文窗口").font(.headline)
                    Text(amount).monospacedDigit()
                    ProgressView(value: min(fraction, 1))
                    Text(info.source).font(.callout)
                    if info.limit > 0 {
                        Text("自动压缩阈值  " + info.limit.formatted())
                    } else if model?["compact_tokens"].raw as? Int == 0 {
                        Text("自动压缩已关闭")
                    }
                    Text("按所选模型的窗口计算。新草稿和后续工具输出尚未计入。").font(.caption).foregroundStyle(.secondary).fixedSize(
                        horizontal: false, vertical: true)
                }.padding(16).frame(width: 290)
            }
    }
}
