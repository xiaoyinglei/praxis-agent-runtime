import SwiftUI

struct MemoryPreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var data = JSON()
    @ViewState private var key = ""
    @ViewState private var title = ""
    @ViewState private var text = ""
    @ViewState private var kind = "fact"
    @ViewState private var editing = false
    @ViewState private var form = false
    @ViewState private var removal: String?
    @ViewState private var history = JSON()
    @ViewState private var historyKey = ""

    var body: some View {
        if let workspace = store.workspace {
            Section("工作区记忆") {
                Toggle(
                    "在新的前台任务中启用记忆",
                    isOn: Binding(get: { workspace.enableMemory }, set: { store.updateProject(\.enableMemory, $0) }))
                Text("仅用于当前项目。启用后，相关记忆可进入模型上下文。自动提取会使用模型，可能产生费用。后台宿主使用自身配置。").font(.callout).foregroundStyle(.secondary)
                if !data.isNull {
                    Toggle("读取记忆", isOn: flag("use_memories"))
                    Toggle("自动提取记忆", isOn: flag("generate_memories"))
                    if let job = data["job"]["status"].raw as? String {
                        LabeledContent("提取状态", value: job)
                    }
                }
            }.task { await activity.load { data = try await store.request("memory-status") } }
            if !data.isNull {
                if form {
                    Section(editing ? "编辑记忆" : "新增记忆") {
                        TextField("标识", text: $key, prompt: Text("如 project-style")).disabled(editing)
                        TextField("标题（可选）", text: $title)
                        Picker("类型", selection: $kind) {
                            Text("事实").tag("fact")
                            Text("偏好").tag("preference")
                            Text("参考").tag("reference")
                        }
                        TextEditor(text: $text).frame(height: 70).accessibilityLabel("记忆内容")
                        HStack {
                            Text("\(text.count) / 2000").foregroundStyle(.secondary)
                            Spacer()
                            Button("取消") { form = false }
                            Button("保存记忆") {
                                update(
                                    editing ? "memory-edit" : "memory-add",
                                    ["key": key, "title": title, "text": text, "kind": kind])
                            }.disabled(key.isEmpty || text.isEmpty || text.count > 2000).buttonStyle(.borderedProminent)
                        }
                    }
                }
                Section {
                    HStack {
                        Text("\(data["total_entries"].int) 条记忆 · 版本 \(data["version"].int)").foregroundStyle(.secondary)
                        Spacer()
                        Button("刷新") { update("memory-status") }
                        Button("新增记忆…") { begin(nil) }
                    }
                    ForEach(data["entries"].array, id: \.["key"].string) { entry in
                        let id = entry["key"].string
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(entry["title"].string).bold()
                                Spacer()
                                Button("历史") { explain(id, 0) }
                                Button("编辑") { begin(entry) }
                                Button("删除…", role: .destructive) { removal = id }
                            }
                            Text(id + " · " + entry["kind"].string + " · " + entry["origin"].string).font(.caption)
                                .foregroundStyle(.secondary)
                            Text(verbatim: entry["text"].string).textSelection(.enabled)
                        }
                    }
                }.alert(
                    "删除这条工作区记忆？", isPresented: Binding(get: { removal != nil }, set: { if !$0 { removal = nil } }),
                    presenting: removal
                ) { id in
                    Button("删除", role: .destructive) { update("memory-delete", ["key": id]) }
                    Button("取消", role: .cancel) {}
                } message: { id in
                    Text(id)
                }
                if !history.isNull {
                    Section("修订历史 · " + historyKey) {
                        Text(history["history"].pretty).font(.caption.monospaced()).textSelection(.enabled)
                        HStack {
                            Button("关闭历史") { history = JSON() }
                            if let offset = history["next_offset"].raw as? Int {
                                Button("下一页") { explain(historyKey, offset) }
                            }
                        }
                    }
                }
            }
        } else {
            ChooseWorkspaceRow()
        }
    }

    private func flag(_ name: String) -> Binding<Bool> {
        Binding(
            get: { data[name].bool },
            set: { value in
                update(
                    "memory-configure",
                    [
                        "use_memories": name == "use_memories" ? value : data["use_memories"].bool,
                        "generate_memories": name == "generate_memories" ? value : data["generate_memories"].bool,
                    ])
            })
    }
    private func begin(_ entry: JSON?) {
        key = entry?["key"].string ?? ""
        title = entry?["title"].string ?? ""
        text = entry?["text"].string ?? ""
        kind = entry?["kind"].string ?? "fact"
        editing = entry != nil
        form = true
    }
    private func explain(_ id: String, _ offset: Int) {
        activity.perform {
            history = try await store.request("memory-explain", ["key": id, "offset": offset])
            historyKey = id
            return ""
        }
    }
    private func update(_ op: String, _ fields: [String: Any] = [:]) {
        var payload = fields
        payload["version"] = data["version"].int
        let scope = store.project
        activity.perform {
            guard scope == store.project else { throw WorkbenchError("工作区已切换。") }
            data = try await store.request(op, payload)
            history = JSON()
            if op == "memory-add" || op == "memory-edit" { form = false }
            return op == "memory-status" ? "已刷新。" : "已更新工作区记忆。"
        }
    }
}

struct GitPreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var status = JSON()
    @ViewState private var account = ""
    @ViewState private var branch = ""
    @ViewState private var message = ""
    @ViewState private var slug = ""
    @ViewState private var confirm: String?
    @ViewState private var fields: [String: Any] = [:]
    @ViewState private var details = ""
    var body: some View {
        Section("GitHub 账号") {
            HStack {
                Label(account.isEmpty ? "通过本机 GitHub CLI 验证" : "@" + account, systemImage: "person.crop.circle")
                Spacer()
                Button("验证账号") {
                    activity.perform("正在验证 GitHub…") {
                        account = ""
                        account = try await store.request("github-account")["login"].string
                        return "已通过 GitHub API 验证账号。"
                    }
                }
                Button("MCP 连接…") { store.settingsPage = "mcp" }
            }
            if account.isEmpty {
                Text("未登录时，在终端运行 gh auth login --hostname github.com。Git 远程仓库、CLI 账号和 MCP 分别验证。").font(.callout)
                    .foregroundStyle(.secondary).textSelection(.enabled)
            }
        }
        if store.workspace != nil {
            Section("本地仓库") {
                HStack {
                    Text(
                        status["repository"].bool
                            ? (status["branch"].string.isEmpty ? "分离的 HEAD" : status["branch"].string) : "尚未初始化")
                    Spacer()
                    Button("刷新") { perform("git-status") }
                    if !status.isNull && !status["repository"].bool {
                        Button("初始化…") { ask("git-init", "在当前项目创建本地 Git 仓库") }
                    }
                }
                if status["repository"].bool {
                    HStack {
                        TextField("新分支", text: $branch)
                        Button("创建并切换…") { ask("git-create", "创建并切换到 " + branch, ["branch": branch]) }.disabled(
                            branch.isEmpty)
                        Menu("切换分支") {
                            ForEach(status["branches"].array, id: \.string) { b in
                                Button(b.string) { ask("git-switch", "切换到 " + b.string, ["branch": b.string]) }
                                    .disabled(b.string == status["branch"].string)
                            }
                        }.fixedSize()
                    }
                    if !status["upstream"].string.isEmpty {
                        Text(status["upstream"].string + " · 领先 \(status["ahead"].int) · 落后 \(status["behind"].int)")
                            .foregroundStyle(.secondary)
                    }
                }
            }.task { await activity.load { try await load("git-status", [:]) } }
                .alert(
                    "确认 Git 操作？", isPresented: Binding(get: { confirm != nil }, set: { if !$0 { confirm = nil } }),
                    presenting: confirm
                ) { op in
                    Button("执行") { perform(op, fields) }
                    Button("取消", role: .cancel) {}
                } message: { _ in
                    Text(verbatim: details)
                }
            if status["repository"].bool {
                remote
                changes
            }
        } else {
            ChooseWorkspaceRow()
        }
    }
    @ViewBuilder var remote: some View {
        Section("远程仓库 · origin") {
            if !status["origin"].bool {
                HStack {
                    TextField("GitHub 仓库", text: $slug, prompt: Text("owner/repository"))
                    Button("关联…") {
                        ask("git-link", "添加 https://github.com/" + slug + " 为 origin。不会上传文件。", ["slug": slug])
                    }.disabled(slug.isEmpty)
                }
            } else if let url = URL(string: status["github"].string), url.host == "github.com" {
                Link(url.absoluteString, destination: url)
                HStack {
                    Button("获取远程更新…") { ask("git-fetch", "从 " + url.absoluteString + " 获取更新") }
                    Button("快进拉取…") {
                        ask("git-pull", "从 " + url.absoluteString + " 快进拉取分支 " + status["branch"].string)
                    }.disabled(!status["changes"].array.isEmpty || status["branch"].string.isEmpty)
                    Button("推送…") {
                        ask(
                            "git-push",
                            "推送本地提交至 " + status["push"].string + " 的 " + status["branch"].string + " 分支并设置上游。")
                    }.disabled(status["push"].string.isEmpty || status["branch"].string.isEmpty)
                }
            } else {
                Text("已配置其他来源的 origin。请在终端管理该远程仓库。")
            }
        }
    }
    @ViewBuilder var changes: some View {
        let files = status["changes"].array
        Section("文件变更 · \(files.count)") {
            if files.isEmpty { Text("工作区干净").foregroundStyle(.secondary) }
            ForEach(files, id: \.["path"].string) { file in
                HStack {
                    Text(file["code"].string).monospaced()
                    Text(verbatim: file["path"].string).lineLimit(2).truncationMode(.middle).textSelection(.enabled)
                    Spacer()
                    if file["staged"].bool { Button("取消暂存") { perform("git-unstage", ["path": file["path"].string]) } }
                    if file["unstaged"].bool { Button("暂存") { perform("git-stage", ["path": file["path"].string]) } }
                }
            }
            HStack {
                TextField("提交信息", text: $message)
                Button("提交暂存内容…") {
                    let names = files.filter { $0["staged"].bool }.map { $0["path"].string }
                    ask(
                        "git-commit",
                        "提交到 " + status["branch"].string + " · " + message + "\n" + names.joined(separator: "\n"),
                        ["message": message])
                }.disabled(message.isEmpty || !files.contains { $0["staged"].bool })
            }
        }
        if !status["history"].array.isEmpty {
            Section("最近提交") {
                Text(verbatim: status["history"].array.map(\.string).joined(separator: "\n")).font(
                    .callout.monospaced()
                ).textSelection(.enabled)
            }
        }
    }
    func ask(_ op: String, _ text: String, _ extra: [String: Any] = [:]) {
        fields = extra
        details = text
        confirm = op
    }
    func perform(_ op: String, _ extra: [String: Any] = [:]) {
        let scope = store.project
        activity.perform {
            guard store.project == scope else { throw WorkbenchError("工作区已切换。") }
            try await load(op, extra)
            if op == "git-commit" { message = "" }
            if op == "git-create" { branch = "" }
            return op == "git-status" ? "仓库状态已刷新。" : "Git 操作完成。"
        }
    }
    func load(_ op: String, _ extra: [String: Any]) async throws {
        var request = extra
        request["revision"] = status["revision"].string
        let scope = store.project
        let next = try await store.request(op, request)
        guard store.project == scope else { return }
        status = next
        if let i = store.workspaces.firstIndex(where: { $0.id == scope }),
            store.workspaces[i].branch != next["branch"].string
        {
            store.workspaces[i].branch = next["branch"].string
            store.save()
        }
    }
}
