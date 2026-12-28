import SwiftUI

struct SearchPreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var draft = SearchDraft()
    @ViewState private var info = JSON()

    var body: some View {
        Section("当前配置") {
            if info.isNull {
                Text(activity.failed ? "无法读取搜索设置。" : "正在读取搜索设置…").foregroundStyle(.secondary)
            } else {
                let provider = info["provider"].string
                let name = SearchDraft.names[provider] ?? provider
                let source = info["provider_source"].string
                let saved = info["configured_provider"].string
                if info["configured"].bool {
                    SettingCaption(name, info["has_credential"].bool ? "已有搜索凭据。" : "缺少搜索凭据。")
                } else if info["legacy"].isNull {
                    Text("还没有配置网页搜索。")
                }
                if !info["legacy"].isNull {
                    LabeledContent("可将旧版搜索密钥导入钥匙串。") {
                        Button("导入旧配置") { submit("search-import") }
                    }
                }
                if !source.isEmpty {
                    Text(source == "web.json" ? "供应商来自本机 web.json。" : "启动环境变量 \(source) 将供应商指定为 \(name)。")
                    if saved != provider, let previous = SearchDraft.names[saved] {
                        Text("web.json 中仍保存着 \(previous)。")
                    }
                }
                LabeledContent("网页工具默认连接", value: info["uses_proxy"].bool ? "代理" : "直连")
            }
        }.task {
            await activity.load { update(try await store.request("search-status")) }
        }
        if !info.isNull {
            Section("搜索供应商") {
                Picker("供应商", selection: Binding(get: { draft.provider }, set: { draft.choose($0) })) {
                    ForEach(["deepseek", "brave", "tavily"], id: \.self) { Text(SearchDraft.names[$0] ?? $0).tag($0) }
                }
                SecureField("搜索 API 密钥", text: $draft.credential, prompt: Text("留空使用已有凭据"))
                TextField("凭据环境变量", text: $draft.environment)
                Text("测试会向所选供应商发送一次固定的公开查询。").font(.callout).foregroundStyle(.secondary)
                HStack {
                    Spacer()
                    Button("测试搜索") { submit("search-check") }
                    Button("保存搜索配置") { submit("search-save") }.buttonStyle(.borderedProminent)
                }
            }
        }
    }

    private func update(_ status: JSON) {
        info = status
        draft.choose(status["provider"].string)
        draft.environment = status["api_key_env"].string
    }

    private func submit(_ op: String) {
        activity.perform {
            let fields = op == "search-import" ? ["provider": info["legacy"].string] : draft.fields
            let result = try await store.request(op, fields)
            if op == "search-check" {
                guard result["ok"].bool else { throw WorkbenchError(result["detail"].string) }
                return "搜索连接通过，返回 \(result["count"].int) 条结果。"
            }
            update(result)
            return "搜索配置已保存。"
        }
    }
}

struct PluginPreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var status = JSON()

    var body: some View {
        Section {
            if status.isNull {
                Text(activity.failed ? "无法读取 Browser 状态。" : "正在读取 Browser 状态…").foregroundStyle(.secondary)
            } else {
                let installed = status["installed"].bool
                let enabled = status["enabled"].bool
                let label = installed ? (enabled ? "已启用" : "已停用") : "未安装"
                HStack {
                    SettingCaption(
                        "Browser",
                        [label, status["version"].string, "使用本机 Chrome"]
                            .filter { !$0.isEmpty }.joined(separator: " · "))
                    Spacer()
                    Button(installed ? (enabled ? "停用" : "启用") : "安装") {
                        let op = installed ? (enabled ? "plugin-disable" : "plugin-enable") : "plugin-install"
                        activity.perform {
                            status = try await store.request(op)
                            return "Browser 设置已更新。"
                        }
                    }
                }
            }
        }.task {
            await activity.load { status = try await store.request("plugin-status") }
        }
        if store.settingsPage == "browser" {
            Section("共享 Chrome 标签页") {
                Text("安装官方 Playwright 扩展后，开启共享并发送任务。在工作台中审批后，前往 Chrome 选择要共享的标签页。")
                    .fixedSize(horizontal: false, vertical: true)
                Button("在 Chrome 中打开扩展说明") {
                    activity.perform {
                        guard let app = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.google.Chrome")
                        else {
                            throw WorkbenchError("请先安装 Google Chrome。")
                        }
                        guard let guide = URL(string: "https://playwright.dev/mcp/configuration/browser-extension")
                        else {
                            throw WorkbenchError("扩展说明地址无效。")
                        }
                        _ = try await NSWorkspace.shared.open([guide], withApplicationAt: app, configuration: .init())
                        return ""
                    }
                }
                if let thread = store.current {
                    ShareBrowser(thread: thread, enabled: status["enabled"].bool)
                } else {
                    Text("新建或选择会话后可为下一轮共享。").foregroundStyle(.secondary)
                }
            }
        } else {
            Section("管理扩展") {
                LabeledContent("共享 Chrome 标签页") { Button("浏览器…") { store.settingsPage = "browser" } }
                LabeledContent("连接外部工具与服务") { Button("MCP 连接…") { store.settingsPage = "mcp" } }
                LabeledContent("查看工作区和个人目录中的流程") { Button("Skills…") { store.settingsPage = "skills" } }
            }
        }
    }
}

private struct ShareBrowser: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ObservedObject var thread: Conversation
    let enabled: Bool

    var body: some View {
        Toggle(
            "为下一轮共享",
            isOn: Binding(
                get: { thread.shareBrowser },
                set: { share in
                    activity.perform {
                        guard store.current === thread else { throw WorkbenchError("当前会话已切换。") }
                        try await store.setBrowser(share)
                        return share ? "下一轮将请求共享标签页。" : "已取消共享。"
                    }
                })
        ).disabled(!thread.loaded || (!enabled && !thread.shareBrowser))
    }
}

struct SkillPreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var catalog = JSON()
    @ViewState private var expanded = false

    var body: some View {
        Section {
            HStack {
                Button("刷新 Skills") {
                    activity.perform {
                        catalog = try await store.request("skill-sources")
                        return "已刷新 Skills。"
                    }
                }
                Spacer()
                if let thread = store.current { SkillButton(thread: thread, name: nil) }
            }
            if store.workspace == nil {
                ChooseWorkspaceRow()
            } else if !catalog.isNull && catalog["skills"].array.isEmpty {
                Text("此工作区没有可用的 Skill。").foregroundStyle(.secondary)
            }
        }.task {
            await activity.load { catalog = try await store.request("skill-sources") }
        }
        Section {
            DisclosureGroup("管理 Skill 来源", isExpanded: $expanded) {
                Button("添加 Skill 目录…") { add() }
                ForEach(catalog["sources"].array, id: \.["path"].string) { source in
                    let path = source["path"].string
                    HStack {
                        SettingCaption(source["available"].bool ? "已添加" : "目录不可用", path)
                        Spacer()
                        Button("移除来源") {
                            activity.perform {
                                catalog = try await store.request("skill-source-remove", ["path": path])
                                return "已移除 Skill 来源。"
                            }
                        }.help("移除来源会保留目录中的文件")
                    }
                }
                ForEach(catalog["suggestions"].array, id: \.string) { path in
                    HStack {
                        SettingCaption("本机已有的 Skill 目录", path.string)
                        Spacer()
                        Button("选择目录…") { add(suggested: path.string) }
                    }
                }
            }
        }
        Section {
            ForEach(catalog["skills"].array, id: \.["name"].string) { row in
                let project = row["source"].string == "project"
                let name = row["name"].string
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Label(name, systemImage: project ? "folder" : "square.stack").font(.headline)
                        Spacer()
                        if !row["enabled"].bool {
                            Text("不可调用").foregroundStyle(.secondary)
                        } else if let thread = store.current {
                            SkillButton(thread: thread, name: name)
                        }
                    }
                    let summary = skillSummary(row["description"].string)
                    Text(summary.isEmpty ? "可在来源目录查看此 Skill 的说明。" : summary)
                        .foregroundStyle(.secondary).lineLimit(3)
                    DisclosureGroup("查看详情") {
                        SettingCaption(row["when_to_use"].string, (project ? "工作区 · " : "个人目录 · ") + row["path"].string)
                    }
                }.padding(.vertical, 4)
            }
        }
    }

    private func add(suggested: String = "") {
        activity.perform {
            guard let path = try choosePreferenceDirectory(suggested: suggested) else { return "" }
            catalog = try await store.request("skill-source-add", ["path": path])
            return "已添加 Skill 目录。"
        }
    }
}

private struct SkillButton: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ObservedObject var thread: Conversation
    let name: String?

    var body: some View {
        if thread.loaded && (name != nil || thread.skill != nil) {
            Button(name == nil ? "清除所选 Skill" : name == thread.skill ? "已选择" : "用于下一轮") {
                activity.perform {
                    guard store.current === thread else { throw WorkbenchError("当前会话已切换。") }
                    try await store.setSkill(name)
                    if activity.visible && store.current === thread { store.closeSettings() }
                    return ""
                }
            }
        }
    }
}
