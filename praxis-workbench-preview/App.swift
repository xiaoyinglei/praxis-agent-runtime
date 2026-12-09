import AppKit
import UniformTypeIdentifiers
import WebKit

final class Workbench: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKScriptMessageHandler {
    private var window: NSWindow?
    private var webView: WKWebView?
    private var pickedSkillDirectory: String?
    private weak var flashReviewMenuItem: NSMenuItem?
    private let reviewPreference = "flashApprovalReview"
    private lazy var runtime = RuntimeProcess(deliver: { [weak self] line in
        self?.deliverToWeb("window.workbenchRuntimeMessage(line)", arguments: ["line": line])
    }, stopped: { [weak self] in
        self?.deliverToWeb("window.workbenchRuntimeStopped()")
    })
    private var liveMode: Bool { Bundle.main.object(forInfoDictionaryKey: "PraxisLiveMode") as? Bool == true }
    private var flashReviewEnabled: Bool {
        if let enabled = UserDefaults.standard.object(forKey: reviewPreference) as? Bool {
            return enabled
        }
        return ProcessInfo.processInfo.environment["PRAXIS_APPROVAL_MODEL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) == "deepseek-flash"
    }
    private var webRoot: URL { Bundle.main.resourceURL!.appendingPathComponent("web", isDirectory: true) }
    private var stateURL: URL {
        if let path = argument("--state") { return URL(fileURLWithPath: path) }
        if liveMode {
            return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
                .appendingPathComponent("Praxis Workbench", isDirectory: true)
                .appendingPathComponent("window-state.json")
        }
        return Bundle.main.bundleURL.deletingLastPathComponent()
            .appendingPathComponent(".build", isDirectory: true)
            .appendingPathComponent("preview-state.json")
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        installMenus()
        NSApp.applicationIconImage = Self.appIcon()
        let controller = WKUserContentController()
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        config.userContentController = controller
        controller.add(self, name: "workbench")
        controller.addUserScript(WKUserScript(
            source: "window.praxisLiveMode = \(liveMode); window.praxisFlashReviewEnabled = \(flashReviewEnabled);",
            injectionTime: .atDocumentStart, forMainFrameOnly: true
        ))
        if let data = try? Data(contentsOf: stateURL),
           let state = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let safeJSON = try? JSONSerialization.data(withJSONObject: state),
           let json = String(data: safeJSON, encoding: .utf8) {
            controller.addUserScript(WKUserScript(
                source: "window.nativeWorkbenchState = " + json,
                injectionTime: .atDocumentStart,
                forMainFrameOnly: true
            ))
        }

        let screen = NSScreen.main?.visibleFrame.size ?? NSSize(width: 1440, height: 900)
        let width = min(1440, max(850, screen.width - 36))
        let height = min(900, max(610, screen.height - 36))
        let web = WKWebView(frame: NSRect(x: 0, y: 0, width: width, height: height), configuration: config)
        web.navigationDelegate = self
        webView = web

        let main = NSWindow(contentRect: web.frame,
                            styleMask: [.titled, .closable, .resizable, .miniaturizable, .fullSizeContentView],
                            backing: .buffered, defer: false)
        main.title = liveMode ? "Praxis 工作台" : "Praxis 工作台预览"
        main.titleVisibility = .hidden
        main.titlebarAppearsTransparent = true
        main.backgroundColor = NSColor(srgbRed: 0.953, green: 0.933, blue: 0.898, alpha: 1)
        main.minSize = NSSize(width: 850, height: 610)
        main.isReleasedWhenClosed = false
        main.contentView = web
        main.center()
        window = main
        main.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        web.loadFileURL(webRoot.appendingPathComponent("index.html"), allowingReadAccessTo: webRoot)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { !liveMode }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag { window?.makeKeyAndOrderFront(nil) }
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        if liveMode { runtime.disconnect() }
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        let url = action.request.url
        let entry = webRoot.appendingPathComponent("index.html")
        decisionHandler(url?.isFileURL == true && url?.path == entry.path ? .allow : .cancel)
    }

    func userContentController(_ userContentController: WKUserContentController,
                               didReceive message: WKScriptMessage) {
        guard message.frameInfo.isMainFrame,
              message.frameInfo.request.url?.path == webRoot.appendingPathComponent("index.html").path,
              let payload = message.body as? [String: Any], let action = payload["action"] as? String else { return }
        switch action {
        case "save":
            guard let snapshot = payload["state"] as? [String: Any] else { return }
            do {
                let data = try JSONSerialization.data(withJSONObject: snapshot)
                if liveMode {
                    try FileManager.default.createDirectory(at: stateURL.deletingLastPathComponent(),
                                                            withIntermediateDirectories: true,
                                                            attributes: [.posixPermissions: 0o700])
                }
                try data.write(to: stateURL, options: [.atomic])
                webView?.evaluateJavaScript("window.workbenchSaveStatus?.(true)")
            } catch {
                webView?.evaluateJavaScript("window.workbenchSaveStatus?.(false)")
            }
        case "copy":
            guard let text = payload["text"] as? String else { return }
            NSPasteboard.general.clearContents()
            let copied = NSPasteboard.general.setString(text, forType: .string)
            webView?.evaluateJavaScript("window.workbenchCopyStatus?.(\(copied))")
        case "choose-workspace":
            guard liveMode, let window else { return }
            let picker = NSOpenPanel()
            picker.canChooseFiles = false
            picker.canChooseDirectories = true
            picker.allowsMultipleSelection = false
            picker.directoryURL = FileManager.default.homeDirectoryForCurrentUser
            picker.prompt = "打开工作区"
            picker.beginSheetModal(for: window) { [weak self] response in
                guard response == .OK, let url = picker.url else { return }
                self?.deliverToWeb("window.workbenchWorkspaceChosen(path)", arguments: ["path": url.path])
            }
        case "choose-attachment":
            guard liveMode, let window else { return }
            let picker = NSOpenPanel()
            picker.allowedContentTypes = ["txt", "md", "csv", "tsv", "json"].compactMap { UTType(filenameExtension: $0) }
            picker.canChooseDirectories = false
            picker.canChooseFiles = true
            picker.allowsMultipleSelection = false
            picker.prompt = "添加附件"
            picker.beginSheetModal(for: window) { [weak self] response in
                guard let self else { return }
                do {
                    guard response == .OK, let url = picker.url else {
                        deliverToWeb("window.workbenchAttachmentChosen(null)")
                        return
                    }
                    let values = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
                    guard values.isRegularFile == true, let size = values.fileSize, size <= 65_536 else {
                        throw CocoaError(.fileReadTooLarge)
                    }
                    let handle = try FileHandle(forReadingFrom: url)
                    defer { try? handle.close() }
                    let data = try handle.read(upToCount: 65_537) ?? Data()
                    guard data.count <= 65_536 else { throw CocoaError(.fileReadTooLarge) }
                    deliverToWeb("window.workbenchAttachmentChosen({name, data})",
                                 arguments: ["name": url.lastPathComponent, "data": data.base64EncodedString()])
                } catch {
                    deliverToWeb("window.workbenchAttachmentChosen(null, '请选取不超过 64 KiB 的文本附件。')")
                }
            }
        case "choose-skill-directory", "choose-model-dotenv":
            guard liveMode, let window else { return }
            let credentials = action == "choose-model-dotenv"
            let picker = NSOpenPanel()
            picker.canChooseFiles = credentials
            picker.canChooseDirectories = !credentials
            picker.showsHiddenFiles = credentials
            picker.allowsMultipleSelection = false
            picker.message = credentials ? "选择名为 .env 的本机凭据文件。" :
                "选择包含 SKILL.md 的目录，或选择存放多个 Skill 的父目录。"
            picker.prompt = credentials ? "使用 .env" : "添加 Skill 目录"
            if let suggested = payload["suggested"] as? String, suggested.hasPrefix("/") {
                picker.directoryURL = URL(fileURLWithPath: suggested, isDirectory: true).deletingLastPathComponent()
            } else {
                picker.directoryURL = FileManager.default.homeDirectoryForCurrentUser
            }
            pickedSkillDirectory = nil
            picker.beginSheetModal(for: window) { [weak self] response in
                guard response == .OK, let self, let url = picker.url else { return }
                if credentials {
                    guard url.lastPathComponent == ".env" else {
                        deliverToWeb("window.workbenchModelDotenvChosen(null, '请选择名为 .env 的文件。')")
                        return
                    }
                    let directory = url.deletingLastPathComponent().path
                    pickedSkillDirectory = directory
                    deliverToWeb("window.workbenchModelDotenvChosen(path)", arguments: ["path": directory])
                } else {
                    pickedSkillDirectory = url.path
                    deliverToWeb("window.workbenchSkillDirectoryChosen(path)", arguments: ["path": url.path])
                }
            }
        case "open-browser-extension":
            guard liveMode, let guide = URL(string: "https://playwright.dev/mcp/configuration/browser-extension") else { return }
            let chromeID = "com.google.Chrome"
            if let chrome = NSWorkspace.shared.urlForApplication(withBundleIdentifier: chromeID) {
                NSWorkspace.shared.open([guide], withApplicationAt: chrome, configuration: .init()) { [weak self] _, error in
                    guard error != nil else { return }
                    DispatchQueue.main.async {
                        self?.deliverToWeb("window.workbenchBrowserMessage('无法在 Chrome 中打开扩展说明。')")
                    }
                }
            } else {
                deliverToWeb("window.workbenchBrowserMessage('请先安装 Google Chrome。')")
            }
        case "set-flash-review":
            guard liveMode, let enabled = payload["enabled"] as? Bool else { return }
            setFlashReview(enabled)
        case "runtime":
            guard liveMode, var request = payload["request"] as? [String: Any] else { return }
            if ["skill-source-add", "model-dotenv-select"].contains(request["op"] as? String ?? "") {
                guard let path = request["path"] as? String, path == pickedSkillDirectory else { return }
                pickedSkillDirectory = nil
            }
            request["review_model"] = flashReviewEnabled ? "deepseek-flash" : ""
            do {
                try runtime.send(request)
            } catch {
                let response: [String: Any] = [
                    "id": request["id"] ?? NSNull(),
                    "error": "无法启动 Praxis。请确认应用完整，或重新安装。"
                ]
                if let data = try? JSONSerialization.data(withJSONObject: response),
                   let line = String(data: data, encoding: .utf8) {
                    deliverToWeb("window.workbenchRuntimeMessage(line)", arguments: ["line": line])
                }
            }
        default:
            return
        }
    }

    private func deliverToWeb(_ code: String, arguments: [String: Any] = [:]) {
        webView?.callAsyncJavaScript(code, arguments: arguments, in: nil, in: .page,
                                     completionHandler: { _ in })
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard let path = argument("--capture") else { return }
        let delay = argument("--capture-delay").flatMap(Double.init) ?? 0.7
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
            let config = WKSnapshotConfiguration()
            config.snapshotWidth = NSNumber(value: webView.bounds.width)
            webView.takeSnapshot(with: config) { image, error in
                do {
                    if let error { throw error }
                    guard let tiff = image?.tiffRepresentation,
                          let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:])
                    else { throw CocoaError(.fileWriteUnknown) }
                    try png.write(to: URL(fileURLWithPath: path), options: .atomic)
                    print("Window content captured")
                } catch {
                    FileHandle.standardError.write(Data("Snapshot failed: (error)\n".utf8))
                }
                NSApp.terminate(nil)
            }
        }
    }

    private func argument(_ flag: String) -> String? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: flag), index + 1 < arguments.count else { return nil }
        return arguments[index + 1]
    }

    @objc private func toggleFlashReview(_ sender: NSMenuItem) {
        setFlashReview(sender.state != .on)
    }

    private func setFlashReview(_ enabled: Bool) {
        UserDefaults.standard.set(enabled, forKey: reviewPreference)
        flashReviewMenuItem?.state = enabled ? .on : .off
        deliverToWeb("window.workbenchFlashReviewChanged?.(enabled)", arguments: ["enabled": enabled])
    }

    @objc private func openSettings(_ sender: Any?) {
        deliverToWeb("window.workbenchOpenSettings()")
    }

    private func installMenus() {
        let menu = NSMenu()
        NSApp.mainMenu = menu
        let app = NSMenuItem()
        menu.addItem(app)
        app.submenu = NSMenu(title: "Praxis")
        if liveMode {
            let settings = NSMenuItem(title: "设置…", action: #selector(openSettings(_:)), keyEquivalent: ",")
            settings.target = self
            app.submenu?.addItem(settings)
            let review = NSMenuItem(title: "用 Flash 自动审查", action: #selector(toggleFlashReview(_:)), keyEquivalent: "")
            review.target = self
            review.state = flashReviewEnabled ? .on : .off
            review.toolTip = "向 DeepSeek 发送任务文本和工具详情，用于审查符合条件的请求。"
            flashReviewMenuItem = review
            app.submenu?.addItem(review)
            app.submenu?.addItem(.separator())
        }
        app.submenu?.addItem(withTitle: "退出 Praxis", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = NSMenuItem()
        menu.addItem(edit)
        edit.submenu = NSMenu(title: "编辑")
        for (title, action, key) in [
            ("撤销", "undo:", "z"), ("重做", "redo:", "Z"),
            ("剪切", "cut:", "x"), ("复制", "copy:", "c"), ("粘贴", "paste:", "v"), ("全选", "selectAll:", "a")
        ] {
            edit.submenu?.addItem(withTitle: title, action: NSSelectorFromString(action), keyEquivalent: key)
        }
        let windows = NSMenuItem()
        menu.addItem(windows)
        windows.submenu = NSMenu(title: "窗口")
        NSApp.windowsMenu = windows.submenu
        windows.submenu?.addItem(withTitle: "关闭窗口", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        windows.submenu?.addItem(withTitle: "最小化", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
    }

    static func appIcon() -> NSImage {
        NSImage(size: NSSize(width: 128, height: 128), flipped: false) { _ in
            NSColor(srgbRed: 0.64, green: 0.24, blue: 0.14, alpha: 1).setFill()
            NSBezierPath(roundedRect: NSRect(x: 9, y: 9, width: 110, height: 110), xRadius: 25, yRadius: 25).fill()
            let mark = NSBezierPath()
            mark.lineWidth = 7
            mark.lineCapStyle = .round
            mark.lineJoinStyle = .round
            for (x, y, h, v) in [(34.0, 34.0, 15.0, 15.0), (94, 34, -15, 15), (34, 94, 15, -15), (94, 94, -15, -15)] {
                mark.move(to: NSPoint(x: x + h, y: y))
                mark.line(to: NSPoint(x: x, y: y))
                mark.line(to: NSPoint(x: x, y: y + v))
            }
            NSColor(srgbRed: 1, green: 0.94, blue: 0.86, alpha: 1).set()
            mark.stroke()
            NSBezierPath(roundedRect: NSRect(x: 57, y: 57, width: 14, height: 14), xRadius: 3, yRadius: 3).fill()
            return true
        }
    }
}

@main
struct PraxisWorkbenchApplication {
    static func main() {
        let app = NSApplication.shared
        if CommandLine.arguments.count == 3, CommandLine.arguments[1] == "--render-icon" {
            let original = Workbench.appIcon()
            let image = NSImage(size: NSSize(width: 1024, height: 1024), flipped: false) { rect in
                original.draw(in: rect)
                return true
            }
            guard let tiff = image.tiffRepresentation,
                  let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]) else {
                exit(1)
            }
            do { try png.write(to: URL(fileURLWithPath: CommandLine.arguments[2])) }
            catch { exit(1) }
            return
        }
        let delegate = Workbench()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        app.run()
    }
}
