import SwiftUI

@MainActor final class Workbench: ObservableObject {
    let client = RuntimeClient()
    let stateURL: URL
    @Published var workspaces: [Workspace] = []
    @Published var temporaryGitHub: Set<String> = []
    func usesGitHubCLI(_ workspace: Workspace?) -> Bool {
        guard let workspace else { return false }
        return workspace.githubCLI || temporaryGitHub.contains(workspace.id)
    }
    @Published var threads: [Conversation] = []
    @Published var active = ""
    @Published var project = ""
    @Published var models: [JSON] = []
    @Published var modelError = ""
    @Published var settingsPage = "general"
    @Published var appearance = "system" { didSet { applyAppearance() } }
    @Published var sidebarHidden = false
    @Published var profileName = ""
    @Published var flashReview = false {
        didSet { UserDefaults.standard.set(flashReview, forKey: "flashApprovalReview") }
    }
    @Published var modeChoice = "auto"
    func applyApproval(_ newValue: String, original: String) throws {
        guard newValue != original else { return }
        guard modeChoice == original else {
            throw WorkbenchError("审批策略已在其他窗口更改，请重新选择。")
        }
        modeChoice = newValue
        if let c = current, !c.blocked { c.mode = newValue }
        guard save() else { throw WorkbenchError("审批策略仅在本次运行生效，本机状态保存失败。") }
    }
    @Published var effortChoice = ""
    @Published var modelChoice = ""
    @Published var guide = false
    @Published var guideStep = 0
    @Published var query = ""
    @Published var searchFocus = UUID()
    @Published var alert = ""
    @Published var saved = true
    @Published var trashOpen = false
    @Published var directoryThread: Conversation?
    var showPreferences: () -> Void = {}
    var closePreferences: () -> Void = {}
    var showMain: () -> Void = {}
    private var lastThread: [String: String] = [:]
    private var modelGeneration = 0
    private var pendingSave: Task<Void, Never>?
    private var polling: Task<Void, Never>?
    private var onboardingComplete = false
    private var skipped = false
    private var allowSave = true
    var workspace: Workspace? { workspaces.first { $0.id == project } }
    var current: Conversation? { threads.first { $0.id == active && $0.workspace == project && $0.trashedAt == nil } }
    var readyModel: JSON? {
        models.first { $0["available"].bool && $0["is_default"].bool } ?? models.first { $0["available"].bool }
    }
    var filtered: [Conversation] {
        threads.filter {
            $0.workspace == project && $0.trashedAt == nil
                && (query.isEmpty || $0.title.localizedCaseInsensitiveContains(query))
        }
    }

    init(stateURL: URL) {
        self.stateURL = stateURL
        flashReview =
            UserDefaults.standard.object(forKey: "flashApprovalReview") as? Bool
            ?? (ProcessInfo.processInfo.environment["PRAXIS_APPROVAL_MODEL"] == "deepseek-flash")
        client.event = { [weak self] packet in self?.receive(packet) }
        client.disconnected = { [weak self] in
            guard let self else { return }
            for thread in self.threads {
                thread.sending = false
                thread.busy = false
                thread.clearStream()
            }
            self.alert = "本机进程已断开，请检查任务状态。"
        }
        guard FileManager.default.fileExists(atPath: stateURL.path) else {
            guide = true
            return
        }
        do {
            let data = try Data(contentsOf: stateURL)
            let state = JSON(try JSONSerialization.jsonObject(with: data))
            guard state["version"].int == 1, state["workspaces"].raw is [Any], state["threads"].raw is [Any]
            else { throw WorkbenchError("无法识别工作台状态格式。") }
            workspaces = state["workspaces"].array.map(Workspace.init)
            threads = state["threads"].array.map(Conversation.init)
            project = state["workspace"].string
            active = state["active"].string
            lastThread = state["lastThread"].raw as? [String: String] ?? [:]
            appearance = state["appearance"].raw as? String ?? "system"
            sidebarHidden = state["sidebarHidden"].bool
            profileName = state["profileName"].string
            modeChoice = state["modeChoice"].raw as? String ?? "auto"
            if modeChoice == "never" { modeChoice = "manual" }
            modelChoice = state["modelChoice"].string
            effortChoice = state["effortChoice"].string
            onboardingComplete = state["onboardingComplete"].bool
            skipped = state["onboardingSkipped"].bool
            guide = !onboardingComplete && !skipped && (workspace == nil || state["onboardingStarted"].bool)
            guideStep = state["guideStep"].int
            trashOpen = state["trashOpen"].string == project && !project.isEmpty
        } catch {
            allowSave = false
            saved = false
            alert = "窗口状态无法恢复，已保护原文件。\(error.localizedDescription)"
        }
    }

    func start() async {
        applyAppearance()
        if let current { await refresh(current) }
        await reloadModels()
        for entry in workspaces {
            do { try await open(entry.path, select: false) } catch {
                if entry.id == project { alert = error.localizedDescription }
            }
        }
        save()
        polling = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 700_000_000)
                guard let self, !Task.isCancelled else { return }
                for c in self.threads where c.id == self.active || c.running {
                    await self.refresh(c)
                }
            }
        }
    }
    func stop() {
        polling?.cancel()
        save()
        client.disconnect()
    }
    func saveSoon() {
        pendingSave?.cancel()
        pendingSave = Task { [weak self] in
            do { try await Task.sleep(nanoseconds: 160_000_000) } catch { return }
            self?.save()
        }
    }
    @discardableResult func save() -> Bool {
        guard allowSave else { return false }
        pendingSave?.cancel()
        do {
            let state: [String: Any] = [
                "version": 1, "workspace": project, "active": active, "lastThread": lastThread,
                "workspaces": try JSONSerialization.jsonObject(with: JSONEncoder().encode(workspaces)),
                "threads": threads.map(\.snapshot), "modeChoice": modeChoice, "effortChoice": effortChoice,
                "modelChoice": modelChoice, "profileName": profileName, "appearance": appearance,
                "sidebarHidden": sidebarHidden, "onboardingComplete": onboardingComplete,
                "onboardingStarted": guide, "onboardingSkipped": skipped, "guideStep": guideStep,
                "trashOpen": trashOpen ? project : "",
            ]
            try FileManager.default.createDirectory(
                at: stateURL.deletingLastPathComponent(), withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            try JSONSerialization.data(withJSONObject: state).write(to: stateURL, options: .atomic)
            if !saved { saved = true }
        } catch {
            saved = false
            alert = "无法保存本机状态。\(error.localizedDescription)"
        }
        return saved
    }
    func applyAppearance() {
        NSApp?.appearance =
            appearance == "dark"
            ? NSAppearance(named: .darkAqua) : appearance == "light" ? NSAppearance(named: .aqua) : nil
    }
    func preferences(_ page: String) {
        settingsPage = page
        showPreferences()
    }
    func closeSettings() { closePreferences() }
    func showGuide() {
        closeSettings()
        showMain()
        guideStep = 0
        guide = true
        save()
    }
    func finishGuide(skip: Bool) {
        if skip {
            skipped = true
        } else {
            guard workspace != nil && readyModel != nil else { return }
            onboardingComplete = true
            skipped = false
            if current == nil { newThread() }
        }
        guide = false
        guideStep = 0
        save()
        current?.focus = UUID()
    }
    func modelConfigured() {
        if guide {
            guideStep = 2
            closeSettings()
            showMain()
        }
    }
    func showTurnUsage() {
        closeSettings()
        showMain()
        inspect(.usage)
    }
    func inspect(_ tab: ReviewTab, turn: String? = nil) {
        guard let c = current else { return }
        c.selectedReview = turn
        c.detail = nil
        c.tab = tab
        c.inspector = true
        save()
    }

    func request(_ op: String, _ fields: [String: Any] = [:]) async throws -> JSON {
        var req = fields
        req["workspace"] = workspace?.path
        req["github_cli"] = usesGitHubCLI(workspace)
        req["review_model"] = flashReview ? "deepseek-flash" : ""
        return try await client.send(op, req)
    }
    func directories(_ c: Conversation) -> [String] {
        guard let w = workspaces.first(where: { $0.id == c.workspace }) else { return [] }
        return UserDefaults.standard.stringArray(forKey: c.directoriesKey + w.path) ?? []
    }
    func call(_ op: Operation, _ c: Conversation, _ fields: [String: Any] = [:]) async throws -> JSON {
        guard let w = workspaces.first(where: { $0.id == c.workspace }) else { throw WorkbenchError("找不到工作区。") }
        var req = fields
        req["workspace"] = w.path
        req["enable_memory"] = w.enableMemory
        req["github_cli"] = usesGitHubCLI(w)
        req["thread"] = c.runtimeId
        req["mode"] = c.wireMode
        req["review_model"] = flashReview ? "deepseek-flash" : ""
        req["desktop_approval"] = true
        if [.submit, .resume, .mode, .decide].contains(op) { req["external_read_dirs"] = directories(c) }
        return try await client.send(op.rawValue, req)
    }

    func reloadModels() async {
        modelGeneration += 1
        let token = modelGeneration
        let scope = project
        do {
            let data = try await request("models")
            guard token == modelGeneration && project == scope else { return }
            models = data.array
            modelError = ""
        } catch {
            if token == modelGeneration {
                models = []
                modelError = error.localizedDescription
            }
        }
    }
    func applyModelDefaults(defaultID: String?, effort: String?, target: Conversation?) {
        if let defaultID {
            modelChoice = ""
            target?.model = defaultID
        }
        if let effort {
            effortChoice = effort
            target?.effort = effort
        }
        save()
    }
    func selectedModel(_ c: Conversation) -> JSON? {
        if c.model.isEmpty { return readyModel }
        return models.first { $0["id"].string == c.model }
    }
    func effort(_ c: Conversation) -> String {
        let levels = selectedModel(c)?["efforts"].array.map(\.string) ?? []
        return [c.effort, effortChoice, "high"].first { levels.contains($0) } ?? levels.first ?? ""
    }
    func updateProject(_ key: WritableKeyPath<Workspace, Bool>, _ value: Bool) {
        guard let i = workspaces.firstIndex(where: { $0.id == project }) else { return }
        workspaces[i][keyPath: key] = value
        save()
    }

    func setBackground(_ enabled: Bool) {
        if let index = workspaces.firstIndex(where: { $0.id == project }) {
            workspaces[index].background = enabled
            save()
        }
    }
    func openWorkspace() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.prompt = "打开工作区"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task {
            do { try await open(url.path) } catch { alert = error.localizedDescription }
        }
    }
    func open(_ path: String, select: Bool = true) async throws {
        let data = try await client.send("workspace", ["workspace": path])
        var entry = Workspace(data)
        if let i = workspaces.firstIndex(where: { $0.path == entry.path || $0.path == path }) {
            entry.id = workspaces[i].id
            entry.background = workspaces[i].background
            entry.enableMemory = workspaces[i].enableMemory
            entry.githubCLI = workspaces[i].githubCLI
            workspaces[i] = entry
        } else {
            workspaces.append(entry)
        }
        var known = Set(threads.filter { $0.workspace == entry.id }.map(\.runtimeId))
        for thread in data["threads"].array where known.insert(thread.string).inserted {
            threads.append(makeThread(entry.id, thread.string, title: "会话 " + thread.string.prefix(8)))
        }
        if select {
            selectProject(entry.id, refreshModels: false)
            if current == nil { newThread() }
            await reloadModels()
        }
        save()
    }
    func selectProject(_ id: String, refreshModels: Bool = true) {
        let changed = id != project
        if changed {
            models = []
            project = id
            trashOpen = false
            if refreshModels { Task { await reloadModels() } }
        }
        let candidates = threads.filter { $0.workspace == id && $0.trashedAt == nil }
        select(candidates.first { $0.id == lastThread[id] } ?? candidates.first)
    }
    func select(_ c: Conversation?) {
        active = c?.id ?? ""
        query = ""
        if let c {
            lastThread[c.workspace] = c.id
            c.unread = false
            Task { await refresh(c) }
        }
        save()
    }
    private func makeThread(_ workspace: String, _ id: String, title: String) -> Conversation {
        Conversation(
            JSON([
                "workspace": workspace, "runtimeId": id, "title": title, "model": modelChoice,
                "mode": modeChoice, "effort": effortChoice,
            ]))
    }
    func newThread() {
        guard workspace != nil else {
            openWorkspace()
            return
        }
        let c = makeThread(
            project, UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased(), title: "新会话")
        threads.insert(c, at: 0)
        select(c)
        c.focus = UUID()
    }
    func trash(_ c: Conversation, restore: Bool = false) {
        c.trashedAt = restore ? nil : Date().timeIntervalSince1970 * 1000
        objectWillChange.send()
        if restore {
            select(c)
        } else {
            trashOpen = true
            if c === current || active == c.id { selectProject(project) }
        }
        save()
    }
}
