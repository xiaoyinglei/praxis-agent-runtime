import AppKit
import Darwin
import ImageIO
import UniformTypeIdentifiers
import Vision
import WebKit

private struct AttachmentImportError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

private func canonicalPath(_ path: String) -> String? {
    guard let buffer = path.withCString({ realpath($0, nil) }) else { return nil }
    defer { free(buffer) }
    return String(cString: buffer)
}

private struct ConversationScope {
    let workspace: String
    let thread: String
    private let key: String

    init?(_ message: [String: Any]) {
        guard let path = message["workspace"] as? String, path.hasPrefix("/"),
              let thread = message["thread"] as? String, !thread.isEmpty else { return nil }
        self.workspace = path
        self.thread = thread
        self.key = "externalReadDirectories.\(thread):\(canonicalPath(path) ?? path)"
    }

    var directories: [String] {
        get { UserDefaults.standard.stringArray(forKey: key) ?? [] }
        nonmutating set { UserDefaults.standard.set(newValue, forKey: key) }
    }
}

private final class AttachmentWebView: WKWebView {
    var receiveDrop: (([URL], [NSFilePromiseReceiver]) -> Void)?
    var showDrop: ((Bool) -> Void)?
    private static var fileTypes: [NSPasteboard.PasteboardType] {
        [.fileURL] + NSFilePromiseReceiver.readableDraggedTypes.map { NSPasteboard.PasteboardType(rawValue: $0) }
    }

    func enableAttachmentDrops() {
        registerForDraggedTypes(Self.fileTypes)
    }

    private func accepts(_ sender: NSDraggingInfo) -> Bool {
        sender.draggingPasteboard.availableType(from: Self.fileTypes) != nil
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        guard accepts(sender) else { return super.draggingEntered(sender) }
        showDrop?(true)
        return .copy
    }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation {
        accepts(sender) ? .copy : super.draggingUpdated(sender)
    }

    override func draggingExited(_ sender: NSDraggingInfo?) {
        showDrop?(false)
        super.draggingExited(sender)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        importDragPasteboard(sender.draggingPasteboard) || super.performDragOperation(sender)
    }

    func importDragPasteboard(_ pasteboard: NSPasteboard) -> Bool {
        guard pasteboard.availableType(from: Self.fileTypes) != nil, let receiveDrop else { return false }
        showDrop?(false)
        let urls = pasteboard.readObjects(
            forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]
        ) as? [URL] ?? []
        let promises = urls.isEmpty
            ? pasteboard.readObjects(forClasses: [NSFilePromiseReceiver.self], options: nil)
                as? [NSFilePromiseReceiver] ?? []
            : []
        receiveDrop(urls, promises)
        return true
    }

    override func prepareForDragOperation(_ sender: NSDraggingInfo) -> Bool {
        accepts(sender) || super.prepareForDragOperation(sender)
    }
}

final class Workbench: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKScriptMessageHandler {
    private static let imageExtensions: Set<String> = ["png", "jpg", "jpeg", "heic", "heif", "webp", "tiff", "tif"]
    private static let textExtensions = ["txt", "md", "csv", "tsv", "json"]
    private static let documentExtensions = ["xlsx", "xlsm", "docx", "pdf"]
    private static let maxSourceBytes = 8 * 1024 * 1024
    private static let maxTextBytes = 64 * 1024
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
        let width = min(1440, max(720, screen.width - 36))
        let height = min(860, max(480, screen.height - 64))
        let web = AttachmentWebView(frame: NSRect(x: 0, y: 0, width: width, height: height), configuration: config)
        if liveMode {
            web.receiveDrop = { [weak self] urls, promises in self?.beginAttachmentDrop(urls, promises: promises) }
            web.showDrop = { [weak self] active in
                self?.deliverToWeb("document.body.classList.toggle('attachment-drop-active', active)", arguments: ["active": active])
            }
            web.enableAttachmentDrops()
        }
        web.navigationDelegate = self
        webView = web

        let main = NSWindow(contentRect: web.frame,
                            styleMask: [.titled, .closable, .resizable, .miniaturizable],
                            backing: .buffered, defer: false)
        main.title = liveMode ? "Praxis 工作台" : "Praxis 工作台预览"
        main.backgroundColor = NSColor(srgbRed: 0.953, green: 0.933, blue: 0.898, alpha: 1)
        main.contentMinSize = NSSize(width: 720, height: 480)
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
        if liveMode, action.navigationType == .linkActivated, let url,
           let scheme = url.scheme?.lowercased(), ["https", "http"].contains(scheme), url.host != nil {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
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
        case "external-directories":
            guard liveMode, let scope = ConversationScope(payload) else { return }
            showExternalDirectories(scope)
        case "choose-external-directory":
            guard liveMode, let window, let scope = ConversationScope(payload) else { return }
            let picker = NSOpenPanel()
            picker.canChooseDirectories = true
            picker.canChooseFiles = false
            picker.prompt = "授权读取"
            picker.message = "所选文件夹只授权给当前会话。会话可以读取其中的原文件。"
            picker.beginSheetModal(for: window) { [weak self] response in
                guard let self else { return }
                guard response == .OK, let url = picker.url else {
                    showExternalDirectories(scope)
                    return
                }
                guard let selected = canonicalPath(url.path) else {
                    showExternalDirectories(scope, message: "无法访问所选文件夹。")
                    return
                }
                guard selected != "/" else {
                    showExternalDirectories(scope, message: "请选择一个具体的文件夹。")
                    return
                }
                if selected == scope.workspace || selected.hasPrefix(scope.workspace + "/") {
                    showExternalDirectories(scope, message: "这个文件夹已在当前工作区内。")
                    return
                }
                if !scope.directories.contains(selected) {
                    scope.directories = scope.directories + [selected]
                }
                showExternalDirectories(scope)
            }
        case "revoke-external-directory":
            guard liveMode, let scope = ConversationScope(payload), let path = payload["path"] as? String else { return }
            scope.directories = scope.directories.filter { $0 != path }
            showExternalDirectories(scope)
        case "choose-attachment":
            guard liveMode, let window else { return }
            let remaining = min(4, max(0, payload["remaining"] as? Int ?? 4))
            guard remaining > 0 else {
                deliverToWeb("window.workbenchAttachmentChosen(null, '每轮最多添加 4 个附件。')")
                return
            }
            let picker = NSOpenPanel()
            picker.allowedContentTypes = (Self.textExtensions + Self.documentExtensions + Self.imageExtensions.sorted()).compactMap {
                UTType(filenameExtension: $0)
            }
            picker.canChooseDirectories = false
            picker.canChooseFiles = true
            picker.allowsMultipleSelection = remaining > 1
            picker.prompt = "添加附件"
            picker.message = "可选择 Excel、Word、PDF、图片或文本，最多 \(remaining) 个。"
            picker.beginSheetModal(for: window) { [weak self] response in
                guard response == .OK else {
                    self?.deliverToWeb("window.workbenchAttachmentChosen(null)")
                    return
                }
                self?.importAttachments(picker.urls, remaining: remaining)
            }
        case "choose-skill-directory", "choose-model-dotenv":
            guard liveMode, let window else { return }
            let credentials = action == "choose-model-dotenv"
            let picker = NSOpenPanel()
            picker.canChooseFiles = credentials
            picker.canChooseDirectories = !credentials
            picker.showsHiddenFiles = credentials
            picker.allowsMultipleSelection = false
            picker.message = credentials ? "选择模型凭据文件 .env。" :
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
            request["desktop_approval"] = true
            request.removeValue(forKey: "external_read_dirs")
            if ["submit", "resume", "decide", "mode"].contains(request["op"] as? String ?? ""),
               let scope = ConversationScope(request) {
                request["external_read_dirs"] = scope.directories
            }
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

    private func showExternalDirectories(_ scope: ConversationScope, message: String = "") {
        deliverToWeb("window.workbenchExternalDirectoriesChanged(workspace, thread, directories, message)", arguments: [
            "workspace": scope.workspace, "thread": scope.thread, "directories": scope.directories, "message": message
        ])
    }

    private func beginAttachmentDrop(_ urls: [URL], promises: [NSFilePromiseReceiver]) {
        webView?.callAsyncJavaScript("return window.workbenchBeginAttachmentDrop()", arguments: [:], in: nil,
                                     in: .page) { [weak self] result in
            guard let self, case .success(let value) = result, let remaining = value as? Int, remaining > 0 else { return }
            if !urls.isEmpty {
                importAttachments(urls, remaining: remaining)
            } else {
                receiveAttachmentPromises(promises, remaining: remaining)
            }
        }
    }

    private func receiveAttachmentPromises(_ promises: [NSFilePromiseReceiver], remaining: Int) {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("praxis-drop-" + UUID().uuidString, isDirectory: true)
        guard !promises.isEmpty, promises.count <= remaining else {
            deliverToWeb("window.workbenchAttachmentChosen(null, '请选择可导入的文件，留意附件数量上限。')")
            return
        }
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false,
                                                    attributes: [.posixPermissions: 0o700])
        } catch {
            deliverToWeb("window.workbenchAttachmentChosen(null, '无法接收拖入的文件。')")
            return
        }
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        queue.isSuspended = true
        var pending = 0
        var files: [URL] = []
        var failed = false
        var finished = false // Accessed only on the main queue.
        for promise in promises {
            promise.receivePromisedFiles(atDestination: directory, operationQueue: queue) { [weak self] url, error in
                if error == nil { files.append(url) } else { failed = true }
                pending -= 1
                guard pending == 0 else { return }
                let received = files
                let transferFailed = failed
                DispatchQueue.main.async {
                    guard !finished else { return }
                    finished = true
                    if transferFailed || self == nil {
                        try? FileManager.default.removeItem(at: directory)
                        self?.deliverToWeb("window.workbenchAttachmentChosen(null, '来源应用未能提供完整文件。')")
                    } else {
                        self?.importAttachments(received, remaining: remaining, cleanup: directory)
                    }
                }
            }
            pending += promise.fileNames.count
        }
        if pending == 0 {
            finished = true
            try? FileManager.default.removeItem(at: directory)
            deliverToWeb("window.workbenchAttachmentChosen(null, '来源应用未能提供文件。')")
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 60) { [weak self] in
                guard !finished else { return }
                finished = true
                queue.cancelAllOperations()
                try? FileManager.default.removeItem(at: directory)
                self?.deliverToWeb("window.workbenchAttachmentChosen(null, '等待来源应用提供文件超时。')")
            }
        }
        queue.isSuspended = false
    }

    private func importAttachments(_ urls: [URL], remaining: Int, cleanup: URL? = nil) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            defer { if let cleanup { try? FileManager.default.removeItem(at: cleanup) } }
            do {
                let files = try Self.prepareAttachments(urls, remaining: remaining)
                DispatchQueue.main.async {
                    self?.deliverToWeb("window.workbenchAttachmentChosen(files)", arguments: ["files": files])
                }
            } catch {
                let reason = (error as? AttachmentImportError)?.message ?? "无法读取附件，请确认文件仍可访问。"
                DispatchQueue.main.async {
                    self?.deliverToWeb("window.workbenchAttachmentChosen(null, reason)", arguments: ["reason": reason])
                }
            }
        }
    }

    private static func prepareAttachments(_ urls: [URL], remaining: Int) throws -> [[String: String]] {
        guard !urls.isEmpty, urls.count <= remaining else {
            throw AttachmentImportError(message: "此次最多可选 \(remaining) 个附件。")
        }
        var totalBytes = 0
        return try urls.map { url in
            let name = url.lastPathComponent
            let extensionName = url.pathExtension.lowercased()
            let image = imageExtensions.contains(extensionName)
            let largeFile = image || documentExtensions.contains(extensionName)
            guard largeFile || textExtensions.contains(extensionName) else {
                throw AttachmentImportError(message: "当前不支持「\(name)」的文件格式。")
            }
            let limit = largeFile ? maxSourceBytes : maxTextBytes
            let values = try url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
            guard values.isRegularFile == true else {
                throw AttachmentImportError(message: "请选择普通文件「\(name)」。")
            }
            let sizeMessage = "「\(name)」超过大小限制（\(largeFile ? "8 MiB" : "64 KiB")）。"
            guard let size = values.fileSize, size <= limit else {
                throw AttachmentImportError(message: sizeMessage)
            }
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            let data = try file.read(upToCount: limit + 1) ?? Data()
            guard data.count <= limit else { throw AttachmentImportError(message: sizeMessage) }
            totalBytes += data.count
            guard totalBytes <= 16 * 1024 * 1024 else {
                throw AttachmentImportError(message: "一次导入的文件总大小最多为 16 MiB。")
            }
            if image {
                let recognized = try recognizedImage(data, name: name)
                return ["name": name, "kind": "image-text", "data": recognized.base64EncodedString()]
            }
            return ["name": name, "data": data.base64EncodedString()]
        }
    }

    private static func recognizedImage(_ data: Data, name: String) throws -> Data {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any],
              let width = properties[kCGImagePropertyPixelWidth as String] as? Int,
              let height = properties[kCGImagePropertyPixelHeight as String] as? Int,
              width > 0, height > 0, width <= 40_000_000 / height,
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw AttachmentImportError(message: "无法读取「\(name)」，请检查图片格式，或将图片缩小到 4000 万像素以内。")
        }
        let orientation = (properties[kCGImagePropertyOrientation as String] as? UInt32)
            .flatMap(CGImagePropertyOrientation.init(rawValue:)) ?? .up
        let handler = VNImageRequestHandler(cgImage: image, orientation: orientation)
        let textRequest = VNRecognizeTextRequest()
        textRequest.recognitionLevel = .accurate
        if let supported = try? textRequest.supportedRecognitionLanguages() {
            let languages = ["zh-Hans", "en-US"].filter(supported.contains)
            if !languages.isEmpty { textRequest.recognitionLanguages = languages }
        }
        let classification = VNClassifyImageRequest()
        try? handler.perform([textRequest])
        try? handler.perform([classification])
        let lines = (textRequest.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        let categories = (classification.results ?? []).filter { $0.confidence >= 0.35 }.prefix(3)
            .map(\.identifier)
        var sections = [String]()
        if !lines.isEmpty { sections.append("图片文字\n" + lines.joined(separator: "\n")) }
        if !categories.isEmpty { sections.append("图片类别（自动识别）\n" + categories.joined(separator: "、")) }
        guard !sections.isEmpty else {
            throw AttachmentImportError(message: "「\(name)」未识别出文字或图片类别。请尝试更清晰的图片。")
        }
        let result = Data(sections.joined(separator: "\n\n").utf8)
        guard result.count > maxTextBytes else { return result }
        let note = "\n[图片识别文本已截断。]"
        let prefix = result.prefix(maxTextBytes - note.utf8.count - 3)
        return Data((String(decoding: prefix, as: UTF8.self) + note).utf8)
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

    @objc private func openSettingsPage(_ sender: NSMenuItem) {
        guard let page = sender.representedObject as? String else { return }
        deliverToWeb("window.workbenchOpenSettings(page)", arguments: ["page": page])
    }

    private func settingsMenuItem(_ title: String, page: String) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: #selector(openSettingsPage(_:)), keyEquivalent: "")
        item.target = self
        item.representedObject = page
        return item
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
            app.submenu?.addItem(settingsMenuItem("开始使用…", page: "start"))
            app.submenu?.addItem(.separator())
            app.submenu?.addItem(settingsMenuItem("个人资料…", page: "profile"))
            app.submenu?.addItem(settingsMenuItem("用量…", page: "usage"))
            app.submenu?.addItem(.separator())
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
        if liveMode {
            let extensions = NSMenuItem()
            let extensionsMenu = NSMenu(title: "扩展")
            extensions.submenu = extensionsMenu
            for (title, page) in [("插件…", "plugins"), ("MCP 连接…", "mcp"), ("Skills…", "skills"), ("浏览器…", "browser")] {
                extensionsMenu.addItem(settingsMenuItem(title, page: page))
            }
            menu.addItem(extensions)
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
