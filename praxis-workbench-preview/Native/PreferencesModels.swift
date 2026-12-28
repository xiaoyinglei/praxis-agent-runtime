import SwiftUI

@MainActor func choosePreferenceDirectory(dotenv: Bool = false, suggested: String = "") throws -> String? {
    let panel = NSOpenPanel()
    panel.canChooseFiles = dotenv
    panel.canChooseDirectories = !dotenv
    panel.showsHiddenFiles = dotenv || !suggested.isEmpty
    panel.resolvesAliases = !dotenv
    panel.message = dotenv ? "选择模型凭据文件 .env。" : "选择包含 SKILL.md 的目录，或存放多个 Skill 的父目录。"
    panel.prompt = dotenv ? "使用 .env" : "添加 Skill 目录"
    if suggested.hasPrefix("/") {
        panel.directoryURL = URL(fileURLWithPath: suggested, isDirectory: true)
    }
    guard panel.runModal() == .OK, let url = panel.url else { return nil }
    if !dotenv { return url.path }
    return try modelDotenvDirectory(for: url)
}

// Saving defaults updates the current conversation as well as persistent settings.
// The main window can change conversations while a settings request is pending.
extension Workbench {
    fileprivate var preferenceTarget: PreferenceTarget { PreferenceTarget(workspace: workspace?.path, thread: active) }

    fileprivate func refreshSavedModels(for target: PreferenceTarget, defaultID: String? = nil, effort: String? = nil)
        async throws
    {
        let unchanged = target == preferenceTarget
        applyModelDefaults(defaultID: defaultID, effort: effort, target: unchanged ? current : nil)
        await reloadModels()
        guard saved else { throw WorkbenchError("已更新模型配置，但本机状态保存失败。") }
        guard unchanged else {
            throw WorkbenchError("模型配置已保存。会话已切换，当前会话的模型选择保持不变。")
        }
        if !modelError.isEmpty { throw WorkbenchError("配置已保存，但模型列表刷新失败。\(modelError)") }
    }
}

struct ModelPreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var draft = ModelConnectionDraft()
    @ViewState private var dotenv = JSON()
    @ViewState private var expanded = false

    var body: some View {
        Section("添加或更新连接") {
            Picker("供应商", selection: Binding(get: { draft.provider }, set: { draft.choose($0) })) {
                Text("DeepSeek").tag("deepseek")
                Text("OpenAI").tag("openai")
                Text("OpenAI 兼容").tag("compatible")
                Text("Ollama（本机）").tag("ollama")
            }
            TextField("供应商模型名", text: $draft.model)
            TextField("API 地址", text: $draft.baseURL)
            if draft.provider != "ollama" {
                SecureField("API 密钥", text: $draft.credential, prompt: Text("留空使用已有凭据"))
            }
            DisclosureGroup("连接选项", isExpanded: $expanded) {
                TextField("本地别名", text: $draft.alias, prompt: Text("默认使用供应商模型名"))
                if draft.provider != "ollama" {
                    TextField("凭据环境变量", text: $draft.environment)
                }
                TextField("上下文 Token 上限", text: $draft.context, prompt: Text("模型默认值"))
                TextField("输出 Token 上限", text: $draft.output, prompt: Text("模型默认值"))
            }
            Toggle("设为 Praxis 默认模型", isOn: $draft.makeDefault)
            HStack {
                Spacer()
                Button("测试连接") { connect("model-check") }
                Button("保存模型") { connect("model-save") }.buttonStyle(.borderedProminent)
            }.disabled(draft.model.isEmpty || draft.baseURL.isEmpty)
        }.task {
            await activity.load {
                await store.reloadModels()
                try Task.checkCancellation()
                dotenv = try await store.request("model-dotenv-status")
                if !store.modelError.isEmpty { throw WorkbenchError(store.modelError) }
            }
        }
        Section("已有 .env 凭据") {
            if !dotenv["workspace_path"].isNull {
                SettingCaption(
                    dotenv["workspace_file_exists"].bool ? "工作区 .env" : "此工作区没有 .env",
                    dotenv["workspace_path"].string)
            }
            if !dotenv["selected_path"].isNull {
                HStack {
                    SettingCaption("已选择的凭据文件", dotenv["selected_path"].string)
                    Spacer()
                    Button("取消使用") { changeDotenv(clear: true) }
                }
            }
            Button("选择 .env 文件…") { changeDotenv(clear: false) }
        }
        Section("模型目录") {
            ForEach(
                store.models.filter {
                    $0["available"].bool || ["praxis", "personal"].contains($0["source"].string)
                        || $0["is_default"].bool || $0["legacy_default"].bool
                }, id: \.["id"].string
            ) { row in
                HStack {
                    SettingCaption(row["label"].string, description(row))
                    Spacer()
                    if row["available"].bool {
                        Button("测试连接") { connect("model-check-existing", id: row["id"].string) }
                        if !row["is_default"].bool || row["source"].string != "praxis" {
                            Button("设为默认") { connect("model-default", id: row["id"].string) }
                        }
                    }
                }
            }
        }
    }

    private func description(_ row: JSON) -> String {
        var details = [row["provider"].string]
        if row["source"].string == "personal" { details.append("个人模型") }
        if row["is_default"].bool { details.append("工作台默认") }
        if row["legacy_default"].bool { details.append("旧内核目录默认") }
        details.append(row["available"].bool ? "可使用" : row["reason"].string)
        return details.joined(separator: " · ")
    }

    private func connect(_ op: String, id: String? = nil) {
        let target = store.preferenceTarget
        activity.perform {
            let fields: [String: Any]
            if let id { fields = ["model": id] } else { fields = try draft.fields() }
            let result = try await store.request(op, fields)
            if op == "model-check" || op == "model-check-existing" {
                guard result["ok"].bool else {
                    let reason = result["detail"].string
                    throw WorkbenchError(reason.isEmpty ? "连接失败。" : reason)
                }
                return (["连接通过"] + result["steps"].array.map(\.string)).joined(separator: " / ")
            }
            let saved = result["id"].string
            let makeDefault = op == "model-default" || draft.makeDefault
            if op == "model-save" {
                draft = ModelConnectionDraft()
                expanded = false
            }
            try await store.refreshSavedModels(for: target, defaultID: makeDefault ? saved : nil)
            if activity.visible && store.preferenceTarget == target && store.readyModel != nil {
                store.modelConfigured()
            }
            return "已保存 \(saved)。"
        }
    }

    private func changeDotenv(clear: Bool) {
        let target = store.preferenceTarget
        activity.perform {
            if clear {
                dotenv = try await store.request("model-dotenv-clear")
            } else {
                guard let path = try choosePreferenceDirectory(dotenv: true) else { return "" }
                dotenv = try await store.request("model-dotenv-select", ["path": path])
            }
            try await store.refreshSavedModels(for: target)
            if activity.visible && store.preferenceTarget == target && !clear && store.readyModel != nil {
                store.modelConfigured()
            }
            return clear ? "已取消使用额外的 .env。" : "已选择 .env 凭据文件。"
        }
    }
}

struct DefaultPreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var selected: DefaultModelDraft?
    @ViewState private var policy = JSON()
    @ViewState private var approval = "auto"
    @ViewState private var originalApproval = "auto"
    @ViewState private var profile = ""
    @ViewState private var network = false
    @ViewState private var search = false

    private var available: [JSON] {
        store.models.filter { $0["available"].bool && $0["context_tokens"].raw is Int }
    }

    private func selectModel(_ id: String? = nil) {
        let choice = available.first { row in id.map { row["id"].string == $0 } ?? row["is_default"].bool }
        selected = (choice ?? available.first).map { DefaultModelDraft($0, preferred: store.effortChoice) }
    }

    var body: some View {
        Section("模型与 Token 限制") {
            if let binding = Binding($selected) {
                Picker(
                    "默认模型",
                    selection: Binding(
                        get: { binding.wrappedValue.model["id"].string },
                        set: { selectModel($0) })
                ) {
                    ForEach(available, id: \.["id"].string) { row in
                        Text(row["label"].string).tag(row["id"].string)
                    }
                }
                ModelLimits(draft: binding)
                HStack {
                    Spacer()
                    Button("保存模型默认值") {
                        let target = store.preferenceTarget
                        activity.perform {
                            let draft = binding.wrappedValue
                            let result = try await store.request("model-task-save", draft.fields())
                            try await store.refreshSavedModels(
                                for: target, defaultID: result["id"].string, effort: draft.effort)
                            selectModel()
                            return "模型默认值已保存。"
                        }
                    }.buttonStyle(.borderedProminent)
                }
            } else if !activity.busy {
                LabeledContent("请先连接一个可用的模型。") {
                    Button("连接模型…") { store.settingsPage = "models" }
                }
            }
        }.task {
            await activity.load {
                await store.reloadModels()
                try Task.checkCancellation()
                selectModel()
                if store.workspace != nil { updatePolicy(try await store.request("task-permissions")) }
                if !store.modelError.isEmpty { throw WorkbenchError(store.modelError) }
            }
        }
        Section("权限") {
            if store.workspace == nil {
                ChooseWorkspaceRow()
            } else if !policy.isNull {
                Picker("审批策略", selection: $approval) {
                    Text("请求批准").tag("manual")
                    Text("帮我批准").tag("auto")
                    Text("完全访问权限").tag("full")
                }
                Text(approval == "full" ? "新的前台任务将跳过审批。请仅在可信项目中使用。" : "用于新的前台任务。")
                    .font(.callout).foregroundStyle(.secondary)
                Picker("文件访问", selection: $profile) {
                    Text("工作区读写").tag("workspace")
                    Text("只读").tag("read-only")
                    if policy["profile"].string == "trusted-local" { Text("当前自定义配置").tag("trusted-local") }
                }
                Toggle(isOn: $network) { SettingCaption("网络访问", "开启后仍按工作区网络规则执行。") }
                Toggle(isOn: $search) { SettingCaption("网页搜索", "需要可用的搜索供应商配置。") }
                HStack {
                    Button("配置搜索供应商…") { store.settingsPage = "search" }
                    Spacer()
                    Button("保存权限默认值") {
                        let target = store.preferenceTarget
                        let requested = approval
                        let original = originalApproval
                        activity.perform {
                            guard target == store.preferenceTarget else { throw WorkbenchError("当前会话已切换。") }
                            let result = try await store.request(
                                "task-permissions-save",
                                [
                                    "revision": policy["revision"].raw, "profile": profile, "network": network,
                                    "search": search,
                                ])
                            guard target == store.preferenceTarget else {
                                updatePolicy(result)
                                throw WorkbenchError("工作区权限已保存。会话已切换，审批策略保持不变。")
                            }
                            defer { updatePolicy(result) }
                            do { try store.applyApproval(requested, original: original) } catch {
                                throw WorkbenchError("已保存工作区权限。" + error.localizedDescription)
                            }
                            return "权限默认值已保存。"
                        }
                    }.buttonStyle(.borderedProminent)
                }
            }
        }
    }

    private func updatePolicy(_ value: JSON) {
        policy = value
        approval = store.modeChoice
        originalApproval = approval
        profile = value["profile"].string
        network = value["network"].bool
        search = value["search"].bool
    }
}

private struct ModelLimits: View {
    @Binding var draft: DefaultModelDraft
    private let levels = ["none": "关闭", "low": "低", "high": "高", "max": "最高"]

    var body: some View {
        Picker("默认推理强度", selection: $draft.effort) {
            if draft.efforts.isEmpty { Text("模型默认").tag("") }
            ForEach(draft.efforts, id: \.self) { Text(levels[$0] ?? $0).tag($0) }
        }.disabled(draft.efforts.isEmpty)
        Picker("速度", selection: $draft.speed) {
            ForEach(draft.speeds, id: \.self) { speed in
                Text(speed.isEmpty ? "供应商默认" : speed == "priority" ? "优先" : "标准").tag(speed)
            }
        }.disabled(draft.speeds == [""])
        if draft.speeds.contains("priority") {
            Text("优先档由供应商按服务级别计费。").font(.callout).foregroundStyle(.secondary)
        }
        TextField("模型上下文窗口", text: $draft.context)
        TextField(
            "自动压缩上限", text: $draft.compact,
            prompt: Text("自动 · \(draft.model["default_compact_tokens"].int.formatted())"))
        Text("上下文窗口需大于输出上限 \(draft.model["output_tokens"].int)。压缩上限留空自动计算，填 0 关闭自动压缩。")
            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}
