import SwiftUI

private struct SettingsPage: Identifiable {
    let id, title, symbol: String
    init(_ id: String, _ title: String, _ symbol: String) {
        self.id = id
        self.title = title
        self.symbol = symbol
    }

    static let sections: [(String, [SettingsPage])] = [
        (
            "工作台",
            [
                .init("general", "通用", "gearshape"),
                .init("shortcuts", "键盘快捷键", "keyboard"),
                .init("defaults", "任务默认值", "slider.horizontal.3"),
                .init("memory", "记忆", "brain.head.profile"),
                .init("git", "Git 与 GitHub", "arrow.triangle.branch"),
                .init("models", "模型连接", "cpu"),
                .init("execution", "执行与审批", "checkmark.shield"),
                .init("search", "网页搜索", "magnifyingglass"),
            ]
        ),
        (
            "扩展",
            [
                .init("plugins", "插件", "puzzlepiece.extension"),
                .init("mcp", "MCP 连接", "point.3.connected.trianglepath.dotted"),
                .init("skills", "Skills", "square.stack.3d.up"),
                .init("browser", "浏览器", "globe"),
            ]
        ),
        (
            "个人",
            [
                .init("usage", "用量", "chart.bar"),
                .init("profile", "个人资料", "person.crop.circle"),
            ]
        ),
    ]
}

struct PreferencesView: View {
    @EnvironmentObject var store: Workbench
    @ViewState private var reload = UUID()

    var body: some View {
        HStack(spacing: 0) {
            List(
                selection: Binding<String?>(
                    get: { store.settingsPage },
                    set: {
                        if let selection = $0 { store.settingsPage = selection }
                    })
            ) {
                ForEach(SettingsPage.sections, id: \.0) { section in
                    Section(section.0) {
                        ForEach(section.1) { page in
                            Label(page.title, systemImage: page.symbol).tag(page.id)
                        }
                    }
                }
            }
            .listStyle(.sidebar)
            .frame(width: 178)
            .accessibilityLabel("设置分类")
            Divider()
            SettingsPane(page: store.settingsPage, refresh: { reload = UUID() })
                .id(reload)
                .id(store.settingsPage)
                .id(store.workspace?.path)
        }
        .frame(minWidth: 720, minHeight: 490)
    }
}

// Each pane owns its operation state. Changing workspace or page discards its
// forms, including credentials, and isolates late replies from the new pane.
@MainActor final class PreferenceActivity: ObservableObject {
    @Published var busy = false
    @Published var message = ""
    @Published var failed = false
    var visible = true
    private var started = false

    func load(_ body: () async throws -> Void) async {
        guard !started, visible, !Task.isCancelled else { return }
        started = true
        await run("正在读取设置…") {
            try await body()
            return ""
        }
    }

    func perform(_ progress: String = "正在处理…", _ body: @escaping @MainActor () async throws -> String) {
        guard !busy else { return }
        Task { await run(progress, body) }
    }

    private func run(_ progress: String, _ body: () async throws -> String) async {
        guard !busy, visible, !Task.isCancelled else { return }
        failed = false
        busy = true
        message = progress
        defer { busy = false }
        do { message = try await body() } catch {
            message = error.localizedDescription
            failed = true
        }
    }
}

private struct SettingsPane: View {
    @EnvironmentObject var store: Workbench
    @StateObject private var activity = PreferenceActivity()
    let page: String
    let refresh: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(SettingsPage.sections.flatMap(\.1).first { $0.id == page }?.title ?? "设置")
                    .font(.title3.bold())
                Spacer()
                if let project = store.workspace {
                    Label(project.title, systemImage: "folder").foregroundStyle(.secondary)
                        .lineLimit(1).truncationMode(.middle).help(project.path)
                }
            }.padding(.horizontal, 20).padding(.vertical, 14)
            Divider()
            Form {
                switch page {
                case "shortcuts": ShortcutPreferences()
                case "profile": ProfilePreferences()
                case "usage": UsagePreferences()
                case "execution": ExecutionPreferences()
                case "models": ModelPreferences()
                case "defaults": DefaultPreferences()
                case "search": SearchPreferences()
                case "memory": MemoryPreferences()
                case "git": GitPreferences()
                case "mcp": MCPPreferences()
                case "skills": SkillPreferences()
                case "browser", "plugins": PluginPreferences()
                default: GeneralPreferences()
                }
            }
            .formStyle(.grouped)
            .environmentObject(activity)
            .disabled(activity.busy)
            Divider()
            HStack(spacing: 10) {
                if activity.busy { ProgressView().controlSize(.small) }
                if !activity.message.isEmpty {
                    Text(activity.message).font(.callout)
                        .foregroundStyle(activity.failed ? Color.red : Color.secondary)
                        .textSelection(.enabled).lineLimit(4).help(activity.message).id(activity.message)
                }
                Spacer()
                if activity.failed {
                    Button("重新载入", action: refresh).help("放弃未保存的输入，重新读取本页设置")
                }
                Button("完成") { store.closeSettings() }.keyboardShortcut(.cancelAction)
            }.padding(.horizontal, 18).padding(.vertical, 12)
        }
        .onAppear { activity.visible = true }
        .onDisappear { activity.visible = false }
    }
}

struct SettingCaption: View {
    let title: String
    let detail: String

    init(_ title: String, _ detail: String) {
        self.title = title
        self.detail = detail
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
            if !detail.isEmpty {
                Text(detail).font(.callout).foregroundStyle(.secondary)
            }
        }.fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
    }
}

struct ChooseWorkspaceRow: View {
    @EnvironmentObject var store: Workbench

    var body: some View {
        HStack {
            SettingCaption(store.workspace?.title ?? "尚未打开项目", store.workspace?.path ?? "请先选择本机项目文件夹。")
            Spacer()
            Button("打开文件夹…") { store.openWorkspace() }
        }
    }
}

private struct GeneralPreferences: View {
    @EnvironmentObject var store: Workbench

    var body: some View {
        Section {
            Picker(
                "外观",
                selection: Binding(
                    get: { store.appearance },
                    set: {
                        store.appearance = $0
                        store.save()
                    })
            ) {
                Text("跟随系统").tag("system")
                Text("浅色").tag("light")
                Text("深色").tag("dark")
            }
            Toggle(
                "显示侧边栏",
                isOn: Binding(
                    get: { !store.sidebarHidden },
                    set: {
                        store.sidebarHidden = !$0
                        store.save()
                    }))
            LabeledContent("使用引导") {
                Button("重新查看") { store.showGuide() }
            }
        }
        Section("当前工作区") {
            ChooseWorkspaceRow()
            LabeledContent("文件与网络权限") {
                Button("管理…") { store.settingsPage = "defaults" }
            }
        }
    }
}

private struct ShortcutPreferences: View {
    let shortcuts = [
        ("新建任务", "⌘N"), ("打开工作区", "⌘O"), ("搜索会话", "⌘F"), ("聚焦输入框", "⌘L"),
        ("发送任务", "⌘↩"), ("切换侧边栏", "⌃⌘S"), ("切换检查台", "⌥⌘I"),
        ("概览、变更、用量", "⌘1 / ⌘2 / ⌘3"), ("显示工作台", "⌘0"), ("切换全屏", "⌃⌘F"),
        ("打开设置", "⌘,"), ("键盘快捷键", "⇧⌘/"), ("关闭当前面板或窗口", "⌘W"),
    ]

    var body: some View {
        Section {
            ForEach(shortcuts, id: \.0) { item in
                LabeledContent(item.0) { Text(item.1).monospaced() }
            }
        }
    }
}

private struct ProfilePreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var name = ""

    var body: some View {
        Section {
            TextField("显示名称", text: $name)
                .onAppear { name = store.profileName }
                .onChange(of: name) { name = String($0.prefix(32)) }
            HStack {
                Text("名称仅保存在此 Mac 上，最多 32 个字符。").foregroundStyle(.secondary)
                Spacer()
                Button("保存资料") {
                    name = name.trimmingCharacters(in: .whitespacesAndNewlines)
                    store.profileName = name
                    activity.failed = !store.save()
                    activity.message = activity.failed ? "本机状态保存失败，资料仅在本次运行生效。" : "个人资料已保存。"
                }.buttonStyle(.borderedProminent)
            }
        }
        Section("工作区与凭据") {
            ChooseWorkspaceRow()
            LabeledContent("模型凭据") {
                Button("管理模型…") { store.settingsPage = "models" }
            }
        }
    }
}

private struct UsagePreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var usage = JSON()

    var body: some View {
        if store.workspace == nil {
            ChooseWorkspaceRow()
        } else {
            Section {
                if !usage.isNull {
                    let recorded = usage["recorded_calls"].int
                    let missing = usage["unreported_calls"].int
                    let days = usage["days"].int
                    if recorded == 0 && missing == 0 {
                        Text("最近 \(days) 天没有模型用量记录。")
                    } else {
                        let input = usage["input_tokens"].int
                        let output = usage["output_tokens"].int
                        LabeledContent("最近 \(days) 天的总 Token", value: recorded > 0 ? (input + output).formatted() : "—")
                            .font(.headline)
                        LabeledContent("输入", value: recorded > 0 ? input.formatted() : "—")
                        LabeledContent("输出", value: recorded > 0 ? output.formatted() : "—")
                        LabeledContent("已记录调用", value: recorded.formatted())
                        LabeledContent("其中为估算", value: usage["estimated_calls"].int.formatted())
                        LabeledContent("未返回用量", value: missing.formatted())
                    }
                }
                if store.current?.loaded == true {
                    Button("查看本轮用量") { store.showTurnUsage() }
                }
            }.task { await activity.load { usage = try await store.request("workspace-usage") } }
        }
    }
}

private struct ExecutionPreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var review = JSON()
    @ViewState private var host = JSON()

    var body: some View {
        Section("审批") {
            Toggle(
                "用 DeepSeek Flash 自动审查",
                isOn: Binding(
                    get: { store.flashReview },
                    set: { enabled in
                        store.flashReview = enabled
                        store.save()
                        review = JSON()
                        activity.perform {
                            review = try await store.request("approval-review-status")
                            return ""
                        }
                    }))
            Text("开启后，符合条件的请求会将任务文本和工具详情发送给 DeepSeek。下次发起或恢复前台任务时生效。后台任务使用宿主的审批配置。")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if review.isNull && activity.failed {
                Text("无法读取审批状态。").foregroundStyle(.secondary)
            } else if !review.isNull {
                if !review["enabled"].bool {
                    Text("自动审查已关闭。").foregroundStyle(.secondary)
                } else if review["has_credential"].bool {
                    Label("已找到 Flash 模型凭据", systemImage: "checkmark.circle")
                } else {
                    LabeledContent("缺少 Flash 模型凭据") {
                        Button("配置模型…") { store.settingsPage = "models" }
                    }
                }
            }
        }
        Section("后台任务") {
            if let workspace = store.workspace {
                let running = host["state"].string == "running"
                Toggle("新任务使用后台宿主", isOn: Binding(get: { workspace.background }, set: { store.setBackground($0) }))
                    .disabled(!running && !workspace.background)
                Text("后台任务不支持完全访问权限。窗口关闭后继续执行新任务。后台任务使用 Praxis 默认模型及当前工作区的权限设置。")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if host.isNull && activity.failed { Text("无法读取宿主状态。").foregroundStyle(.secondary) }
                Button(running ? "后台宿主已运行" : "启动后台宿主") {
                    activity.perform("正在启动宿主…") {
                        host = try await store.request("host-start")
                        return host["state"].string == "running" ? "后台宿主已运行。" : "后台宿主尚未就绪。"
                    }
                }.disabled(running || host.isNull)
            } else {
                ChooseWorkspaceRow()
            }
        }
        .task {
            await activity.load {
                var issues: [String] = []
                do { review = try await store.request("approval-review-status") } catch {
                    issues.append("审批状态读取失败。\(error.localizedDescription)")
                }
                try Task.checkCancellation()
                if store.workspace != nil {
                    do { host = try await store.request("host-status") } catch {
                        issues.append("宿主状态读取失败。\(error.localizedDescription)")
                    }
                }
                if !issues.isEmpty { throw WorkbenchError(issues.joined(separator: " ")) }
            }
        }
    }
}
