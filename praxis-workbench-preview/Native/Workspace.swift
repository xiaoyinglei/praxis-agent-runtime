import SwiftUI

struct WorkspaceRoot: View {
    @EnvironmentObject var store: Workbench
    var body: some View {
        Group {
            if store.guide {
                Welcome()
            } else {
                HSplitView {
                    if !store.sidebarHidden { Sidebar().frame(minWidth: 175, idealWidth: 238, maxWidth: 292) }
                    if let c = store.current {
                        TaskArea(c: c).id(c.id)
                    } else {
                        VStack(spacing: 18) {
                            AppMark()
                            Text(store.workspace?.title ?? "打开一个工作区").font(.title.bold())
                            Text(store.workspace == nil ? "选择一个本机项目，管理它的会话、计划与变更。" : "新建任务，或从侧边栏恢复已有会话。")
                                .foregroundStyle(.secondary)
                            Button(store.workspace == nil ? "选择文件夹…" : "新建任务") { store.newThread() }
                                .buttonStyle(.borderedProminent).controlSize(.large)
                            Button("使用引导") { store.showGuide() }.buttonStyle(.link)
                        }.frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }
            }
        }
        .frame(minWidth: 720, minHeight: 480)
        .background(Color(nsColor: .windowBackgroundColor))
        .alert("Praxis", isPresented: Binding(get: { !store.alert.isEmpty }, set: { if !$0 { store.alert = "" } })) {
            Button("好") { store.alert = "" }
        } message: {
            Text(store.alert)
        }
        .sheet(item: $store.directoryThread) { c in DirectoryAccess(c: c) }
    }
}

struct AppMark: View {
    var body: some View {
        Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 84, height: 84)
            .shadow(color: .black.opacity(0.12), radius: 6, y: 3).accessibilityHidden(true)
    }
}

private struct Welcome: View {
    @EnvironmentObject var store: Workbench
    var body: some View {
        VStack(spacing: 16) {
            AppMark()
            Text(["欢迎使用 Praxis", "连接模型", "选择工作区"][min(2, max(store.guideStep, 0))])
                .font(.system(size: 27, weight: .bold))
            Group {
                switch store.guideStep {
                case 1:
                    Text("使用云端 API 或本机 Ollama。可先在模型连接中测试，再保存设置。")
                    if let model = store.readyModel {
                        Label("已配置 · " + model["label"].string, systemImage: "checkmark.circle.fill").foregroundStyle(
                            .green)
                    } else if !store.modelError.isEmpty {
                        Text(store.modelError).foregroundStyle(.red)
                    }
                    Button("配置模型…") { store.preferences("models") }.controlSize(.large)
                    Button("从项目的 .env 读取凭据…") { store.openWorkspace() }.buttonStyle(.link)
                case 2:
                    Text("选择智能体可以按权限读写的项目文件夹。可以先从一个测试项目开始。")
                    Button {
                        store.openWorkspace()
                    } label: {
                        Label(store.workspace?.title ?? "选择项目文件夹…", systemImage: "folder")
                    }.controlSize(.large)
                    if let w = store.workspace { Text(w.path).lineLimit(2).truncationMode(.middle) }
                    if store.readyModel == nil {
                        Button("返回模型配置") { store.guideStep = 1 }.buttonStyle(.link)
                    } else {
                        Text("用 ⌘↩ 发送任务，用 ⌘1 查看执行计划。")
                    }
                default:
                    Text("和智能体一起读懂项目、修改代码、运行测试。")
                    VStack(alignment: .leading, spacing: 12) {
                        Label("草稿和任务记录保存在这台 Mac 上。", systemImage: "internaldrive")
                        Label("云端模型会收到任务和相关文件内容。", systemImage: "cloud")
                        Label("在设置中管理文件、网络和审批权限。", systemImage: "checkmark.shield")
                    }.padding(.vertical, 6)
                }
            }.foregroundStyle(.secondary)
            HStack(spacing: 7) {
                ForEach(0..<3) { i in
                    Circle().fill(i == store.guideStep ? Color.accentColor : Color.secondary.opacity(0.25)).frame(
                        width: 7, height: 7)
                }
            }
            Divider()
            HStack {
                Button("稍后设置") { store.finishGuide(skip: true) }.buttonStyle(.link)
                Spacer()
                if store.guideStep > 0 {
                    Button("上一步") {
                        store.guideStep -= 1
                        store.save()
                    }
                }
                Button(store.guideStep == 2 ? "进入工作台" : "继续") {
                    if store.guideStep == 2 {
                        store.finishGuide(skip: false)
                    } else {
                        store.guideStep += 1
                        store.save()
                    }
                }.keyboardShortcut(.defaultAction).buttonStyle(.borderedProminent)
                    .disabled(
                        store.guideStep > 0
                            && (store.readyModel == nil || (store.guideStep == 2 && store.workspace == nil)))
            }.controlSize(.large)
        }
        .frame(width: 440).padding(28)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 22))
        .overlay(RoundedRectangle(cornerRadius: 22).stroke(.quaternary))
        .shadow(color: .black.opacity(0.08), radius: 26, y: 12)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(
            LinearGradient(
                colors: [Color.accentColor.opacity(0.11), Color(nsColor: .windowBackgroundColor)],
                startPoint: .topLeading, endPoint: .bottomTrailing))
    }
}

private struct Sidebar: View {
    @EnvironmentObject var store: Workbench
    @FocusState private var searching: Bool
    var body: some View {
        VStack(spacing: 0) {
            Button {
                store.newThread()
            } label: {
                HStack {
                    Label("新建任务", systemImage: "square.and.pencil")
                    Spacer()
                    Text("⌘N").foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }.buttonStyle(.plain).padding(.horizontal, 18).padding(.vertical, 13)
            HStack {
                Image(systemName: "magnifyingglass")
                TextField("搜索会话", text: $store.query).textFieldStyle(.plain).focused($searching).onSubmit {
                    if let first = store.filtered.first {
                        store.select(first)
                        searching = false
                    }
                }
                if !store.query.isEmpty {
                    Button {
                        store.query = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                    }.buttonStyle(.plain)
                }
            }.padding(6).background(.quaternary, in: RoundedRectangle(cornerRadius: 8)).padding(.horizontal, 12)
            List {
                Section {
                    ForEach(store.workspaces) { w in
                        Button {
                            store.selectProject(w.id)
                        } label: {
                            HStack {
                                Label(w.title, systemImage: w.id == store.project ? "folder.fill" : "folder").lineLimit(
                                    1)
                                Spacer()
                                if w.id == store.project {
                                    Image(systemName: "checkmark").font(.caption).foregroundStyle(.tint)
                                }
                            }.contentShape(Rectangle())
                        }.buttonStyle(.plain).help(w.path)
                    }
                    if store.workspaces.isEmpty { Button("打开文件夹…") { store.openWorkspace() }.buttonStyle(.link) }
                } header: {
                    HStack {
                        Text("工作区")
                        Spacer()
                        Button {
                            store.openWorkspace()
                        } label: {
                            Image(systemName: "plus")
                        }.buttonStyle(.plain).help("打开工作区 ⌘O")
                    }
                }
                Section("会话") {
                    ForEach(store.filtered) { c in ThreadRow(c: c) }
                    if store.filtered.isEmpty {
                        Text(store.query.isEmpty ? "暂无会话" : "没有匹配的会话").foregroundStyle(.secondary)
                    }
                }
                let trash = store.threads.filter { $0.workspace == store.project && $0.trashedAt != nil }
                if !trash.isEmpty {
                    DisclosureGroup("废纸篓 · \(trash.count)", isExpanded: $store.trashOpen) {
                        ForEach(trash) { c in
                            HStack {
                                Text(c.title).lineLimit(1)
                                Spacer()
                                Button("恢复") { store.trash(c, restore: true) }.buttonStyle(.link)
                            }
                        }
                    }
                }
            }.listStyle(.sidebar).scrollContentBackground(.hidden)
            Divider()
            HStack {
                Button {
                    store.preferences("profile")
                } label: {
                    Label(store.profileName.isEmpty ? "个人资料" : store.profileName, systemImage: "person.crop.circle")
                        .lineLimit(1)
                }
                Spacer()
                Button {
                    store.preferences("usage")
                } label: {
                    Image(systemName: "gauge")
                }.help("工作区用量")
                Button {
                    store.preferences("general")
                } label: {
                    Image(systemName: "gearshape")
                }.help("设置")
            }.buttonStyle(.borderless).padding(.horizontal, 15).padding(.vertical, 9)
            Label(
                store.saved ? "草稿与进度保存在本机" : "本机保存失败",
                systemImage: store.saved ? "internaldrive" : "exclamationmark.triangle"
            )
            .font(.caption).foregroundStyle(.secondary).padding(.bottom, 10)
        }
        .background(.thinMaterial)
        .onChange(of: store.searchFocus) { _ in searching = true }
        .onAppear { if !store.query.isEmpty { searching = true } }
    }
}

private struct ThreadRow: View {
    @EnvironmentObject var store: Workbench
    @ObservedObject var c: Conversation
    @ViewBuilder var actions: some View {
        if store.workspace?.background != true {
            Button("管理已授权目录…") { store.directoryThread = c }.disabled(!c.canManageDirectories)
        }
        Button("移到废纸篓", role: .destructive) { store.trash(c) }
    }
    var body: some View {
        HStack(spacing: 6) {
            Button {
                store.select(c)
            } label: {
                HStack(spacing: 7) {
                    Circle().fill(
                        c.running
                            ? Color.accentColor
                            : c.status == "failed"
                                ? .red
                                : c.status == "paused"
                                    ? .orange : c.status == "completed" ? .green : .secondary.opacity(0.5)
                    ).frame(width: 7, height: 7)
                    Text(c.title).lineLimit(1)
                    Spacer(minLength: 0)
                    Text(c.unread ? "新输出" : c.updated).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                }.contentShape(Rectangle())
            }.buttonStyle(.plain)
            Menu {
                actions
            } label: {
                Image(systemName: "ellipsis")
            }.menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
        }.padding(6).background(
            store.active == c.id ? Color.accentColor.opacity(0.15) : .clear, in: RoundedRectangle(cornerRadius: 7)
        )
        .contextMenu { actions }.help(c.title + " · " + c.statusText)
    }
}

private struct TaskArea: View {
    @ObservedObject var c: Conversation
    private var conversation: some View {
        VStack(spacing: 0) {
            Transcript(c: c)
            Composer(c: c)
        }.frame(minWidth: 375, maxWidth: .infinity, maxHeight: .infinity)
    }
    var body: some View {
        GeometryReader { proxy in
            if c.inspector && proxy.size.width >= 800 {
                HSplitView {
                    conversation
                    Inspector(c: c).frame(minWidth: 280, idealWidth: 340, maxWidth: 420)
                }
            } else {
                conversation.frame(width: proxy.size.width, height: proxy.size.height)
                    .overlay(alignment: .trailing) {
                        if c.inspector {
                            Inspector(c: c).frame(width: min(415, proxy.size.width - 15)).shadow(
                                color: .black.opacity(0.18), radius: 14)
                        }
                    }
            }
        }.frame(minWidth: 410)
    }
}
