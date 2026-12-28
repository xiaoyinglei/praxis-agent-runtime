import SwiftUI

struct MCPPreferences: View {
    @EnvironmentObject var store: Workbench
    @EnvironmentObject var activity: PreferenceActivity
    @ViewState private var servers = JSON()
    @ViewState private var tools: [String] = []
    @ViewState private var authorization: JSON?
    @ViewState private var ghConfirm = false
    @ViewState private var draft = MCPDraft()
    @ViewState private var adding = false
    @ViewState private var tokenServer: String?
    @ViewState private var token = ""
    @ViewState private var removal: String?

    var body: some View {
        if store.workspace == nil {
            ChooseWorkspaceRow()
        } else {
            Section {
                HStack {
                    Button("重连并检查") { update("mcp-reconnect") }
                    Spacer()
                    Button(adding ? "取消添加" : "添加服务器…") {
                        draft = MCPDraft()
                        adding.toggle()
                    }
                }
                if !servers.isNull && servers.array.isEmpty {
                    Text("尚未配置 MCP 服务器。").foregroundStyle(.secondary)
                }
            }.task {
                await activity.load { accept(try await store.request("mcp-list")) }
            }.alert(
                "允许工作区访问此域名？",
                isPresented: Binding(get: { authorization != nil }, set: { if !$0 { authorization = nil } }),
                presenting: authorization
            ) { row in
                Button("允许并检查") {
                    update(
                        "mcp-allow-host", name: row["name"].string,
                        extra: ["host": row["host"].string, "revision": row["revision"].string])
                }
                Button("取消", role: .cancel) {}
            } message: { row in
                Text("将 \(row["host"].string) 加入本项目网络允许规则。适用于该域名的访问，工具仍需通过权限检查。域名过滤会限制命令行联网。")
            }
            .alert("通过 GitHub CLI 连接？", isPresented: $ghConfirm) {
                Button("仅本次打开期间") {
                    store.temporaryGitHub.insert(store.project)
                    update("mcp-reconnect")
                }
                Button("在本工作区记住选择") {
                    store.updateProject(\.githubCLI, true)
                    update("mcp-reconnect")
                }
                Button("取消", role: .cancel) {}
            } message: {
                Text("仅在本工作区的前台任务中，使用当前 gh 账号访问官方 GitHub MCP。不会保存令牌。可用权限取决于账号和服务器配置。")
            }
            if !tools.isEmpty {
                DisclosureGroup("已发现 \(tools.count) 个工具") {
                    Text(verbatim: tools.joined(separator: "\n")).font(.caption.monospaced()).textSelection(.enabled)
                }
            }
            if !servers.array.contains(where: { $0["name"].string == "github" }) && !servers.isNull && !adding {
                Button("添加 GitHub MCP（只读）…") {
                    draft = MCPDraft()
                    draft.name = "github"
                    draft.url = "https://api.githubcopilot.com/mcp/"
                    draft.auth = "gh"
                    draft.allowAll = true
                    adding = true
                }
            }
            if adding {
                MCPConnectionForm(draft: $draft) { update("mcp-add") }
            }
            ForEach(servers.array.indices, id: \.self) { index in
                let row = servers.array[index]
                let name = row["name"].string
                let enabled = row["enabled"].bool
                Section(name) {
                    SettingCaption(row["state"].string, row["detail"].string).textSelection(.enabled)
                        .id(row["state"].string + row["detail"].string)
                    if let host = row["host"].raw as? String {
                        HStack {
                            Text(host).font(.caption.monospaced())
                            Spacer()
                            if enabled && row["network"].string == "ask" {
                                Button("允许此域名…") { authorization = row }
                            }
                        }
                    }
                    if row["github"].bool {
                        let useCLI = store.usesGitHubCLI(store.workspace)
                        Text(
                            useCLI
                                ? (store.workspace?.githubCLI == true
                                    ? "GitHub CLI · 本工作区前台任务" : "GitHub CLI · 本次打开期间，仅前台任务")
                                : "当前使用钥匙串。也可使用本机已登录的 gh 账号。"
                        ).foregroundStyle(
                            .secondary)
                        Button(useCLI ? "改用钥匙串" : "使用 GitHub CLI…") {
                            if useCLI {
                                store.temporaryGitHub.remove(store.project)
                                store.updateProject(\.githubCLI, false)
                                update("mcp-reconnect")
                            } else {
                                ghConfirm = true
                            }
                        }.disabled(store.threads.contains(where: { $0.workspace == store.project && $0.blocked }))
                    }
                    HStack {
                        Button(enabled ? "停用" : "启用") {
                            update(enabled ? "mcp-disable" : "mcp-enable", name: name)
                        }
                        if enabled && row["oauth"].bool {
                            Button("OAuth 登录") { update("mcp-login", name: name) }
                        }
                        if row["keychain"].bool && !(row["github"].bool && store.usesGitHubCLI(store.workspace)) {
                            Button(tokenServer == name ? "取消更新" : "更新令牌…") {
                                tokenServer = tokenServer == name ? nil : name
                                token = ""
                            }
                        }
                        Spacer()
                        Button("移除…", role: .destructive) { removal = name }
                    }
                    if row["keychain"].bool && tokenServer == name
                        && !(row["github"].bool && store.usesGitHubCLI(store.workspace))
                    {
                        SecureField("新钥匙串令牌", text: $token)
                        Button("保存令牌") { update("mcp-token", name: name) }
                            .disabled(token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                }
            }.alert(
                "移除 MCP 连接？",
                isPresented: Binding(
                    get: { removal != nil },
                    set: {
                        if !$0 { removal = nil }
                    }), presenting: removal
            ) { name in
                Button("移除", role: .destructive) { update("mcp-remove", name: name) }
                Button("取消", role: .cancel) {}
            } message: { name in
                Text("将从 MCP 配置中移除服务器「\(name)」。")
            }
        }
    }

    private func accept(_ data: JSON) {
        servers = data["servers"]
        tools = data["tools"].array.map(\.string)
    }
    private func update(_ op: String, name: String? = nil, extra: [String: Any] = [:]) {
        let scope = store.project
        let progress = op == "mcp-login" ? "请在浏览器中完成授权，完成后将自动更新。" : "正在处理…"
        activity.perform(progress) {
            guard scope == store.project else { throw WorkbenchError("工作区已切换。") }
            var fields = extra
            if let name { fields["name"] = name }
            if op == "mcp-add" { fields = draft.fields }
            if op == "mcp-token" { fields["bearer"] = token }
            do {
                accept(try await store.request(op, fields))
                if ["mcp-allow-host", "mcp-token"].contains(op), scope == store.project {
                    accept(try await store.request("mcp-reconnect"))
                }
            } catch {
                // Adding can persist a disabled entry when the Keychain write fails.
                if scope == store.project, activity.visible, let refreshed = try? await store.request("mcp-list") {
                    accept(refreshed)
                }
                throw error
            }
            if op == "mcp-add" {
                draft = MCPDraft()
                adding = false
            }
            if op == "mcp-token" || (op == "mcp-remove" && tokenServer == name) {
                token = ""
                tokenServer = nil
            }
            if ["mcp-login", "mcp-reconnect", "mcp-token", "mcp-allow-host"].contains(op) {
                let enabled = servers.array.filter { $0["enabled"].bool }
                let count = enabled.filter { $0["ready"].bool }.count
                activity.failed = count != enabled.count
                return "已就绪 \(count)/\(enabled.count) · 发现 \(tools.count) 个工具。" + (activity.failed ? "请检查未连接的服务器。" : "")
            }
            return "配置已保存。请重连检查工具。"
        }
    }
}

private struct MCPConnectionForm: View {
    @Binding var draft: MCPDraft
    let submit: () -> Void

    var body: some View {
        Section("添加 MCP 服务器") {
            TextField("名称", text: $draft.name)
            Picker("传输", selection: $draft.transport) {
                Text("HTTP").tag("http")
                Text("本机 stdio").tag("stdio")
            }.onChange(of: draft.transport) { _ in draft.bearer = "" }
            if draft.transport == "http" {
                TextField("服务地址", text: $draft.url, prompt: Text("https://…/mcp"))
                Picker("认证", selection: $draft.auth) {
                    if draft.name == "github" || draft.auth == "gh" { Text("GitHub CLI").tag("gh") }
                    Text("OAuth").tag("oauth")
                    Text("钥匙串令牌").tag("keychain")
                    Text("环境变量").tag("env")
                }.onChange(of: draft.auth) { _ in draft.bearer = "" }
                if draft.auth == "gh" { Text("仅支持官方 GitHub MCP。添加后，点「使用 GitHub CLI」确认连接。").foregroundStyle(.secondary) }
                if draft.auth == "keychain" { SecureField("令牌", text: $draft.bearer) }
                if draft.auth == "env" { TextField("令牌环境变量名", text: $draft.bearerEnv) }
                Toggle("准许服务器声明写入工具", isOn: $draft.readWrite)
            } else {
                TextField("可执行文件绝对路径", text: $draft.command, prompt: Text("/path/to/server"))
                TextField("工作目录（可选）", text: $draft.cwd)
                lines("参数（每行一个）", text: $draft.args)
                lines("环境变量引用（每行一个，如 NAME=${VAR}）", text: $draft.environment)
            }
            Toggle("允许该服务器的全部工具进入 Praxis 权限流程", isOn: $draft.allowAll)
            if !draft.allowAll { lines("允许的工具名（每行一个）", text: $draft.tools) }
            HStack {
                Spacer()
                Button("添加服务器", action: submit).buttonStyle(.borderedProminent)
                    .disabled(draft.name.isEmpty || (!draft.allowAll && draft.tools.isEmpty))
            }
        }
    }

    private func lines(_ label: String, text: Binding<String>) -> some View {
        VStack(alignment: .leading) {
            Text(label)
            TextEditor(text: text).font(.body.monospaced())
                .frame(height: 58).accessibilityLabel(label)
                .overlay(RoundedRectangle(cornerRadius: 4).stroke(.quaternary))
        }
    }
}
