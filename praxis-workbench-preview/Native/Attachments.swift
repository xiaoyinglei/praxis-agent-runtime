import AppKit
import Darwin
import ImageIO
import SwiftUI
import UniformTypeIdentifiers
import Vision

private struct AttachmentImportError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

enum AttachmentReader {
    static let imageExtensions: Set<String> = ["png", "jpg", "jpeg", "heic", "heif", "webp", "tiff", "tif"]
    static let textExtensions = ["txt", "md", "csv", "tsv", "json"]
    static let documentExtensions = ["xlsx", "xlsm", "docx", "pdf"]
    static let maxSourceBytes = 8 * 1024 * 1024
    static let maxTextBytes = 64 * 1024
    static func prepareAttachments(_ urls: [URL], remaining: Int) throws -> [[String: String]] {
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
            let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else {
            throw AttachmentImportError(message: "无法读取「\(name)」，请检查图片格式，或将图片缩小到 4000 万像素以内。")
        }
        let orientation =
            (properties[kCGImagePropertyOrientation as String] as? UInt32)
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

}

@MainActor extension Workbench {
    private func receiveAttachmentPromises(_ promises: [NSFilePromiseReceiver], remaining: Int, thread: Conversation) {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("praxis-drop-" + UUID().uuidString, isDirectory: true)
        guard !promises.isEmpty, promises.count <= remaining else {
            thread.importing = false
            thread.message = "请选择可导入的文件，留意附件数量上限。"
            return
        }
        do {
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: false,
                attributes: [.posixPermissions: 0o700])
        } catch {
            thread.importing = false
            thread.message = "无法接收拖入的文件。"
            return
        }
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        queue.isSuspended = true
        var pending = 0
        var files: [URL] = []
        var failed = false
        var finished = false  // Accessed only on the main queue.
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
                        thread.importing = false
                        thread.message = "来源应用未能提供完整文件。"
                    } else {
                        self?.importFiles(received, thread: thread, cleanup: directory)
                    }
                }
            }
            pending += promise.fileNames.count
        }
        if pending == 0 {
            finished = true
            try? FileManager.default.removeItem(at: directory)
            thread.importing = false
            thread.message = "来源应用未能提供文件。"
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 60) {
                guard !finished else { return }
                finished = true
                queue.cancelAllOperations()
                try? FileManager.default.removeItem(at: directory)
                thread.importing = false
                thread.message = "等待来源应用提供文件超时。"
            }
        }
        queue.isSuspended = false
    }

    func chooseFiles(_ c: Conversation) {
        let picker = NSOpenPanel()
        let extensions =
            Array(AttachmentReader.imageExtensions) + AttachmentReader.textExtensions
            + AttachmentReader.documentExtensions
        picker.allowedContentTypes = extensions.compactMap { UTType(filenameExtension: $0) }
        picker.allowsMultipleSelection = true
        picker.prompt = "添加附件"
        picker.message = "每轮最多添加 4 个附件。图片将在本机识别为文字。"
        if picker.runModal() == .OK { importFiles(picker.urls, thread: c) }
    }
    func importFiles(_ urls: [URL], thread: Conversation, cleanup: URL? = nil) {
        thread.importing = true
        Task {
            defer {
                if let cleanup { try? FileManager.default.removeItem(at: cleanup) }
                thread.importing = false
            }
            do {
                if !thread.loaded {
                    await refresh(thread)
                    while thread.refreshing { try await Task.sleep(nanoseconds: 40_000_000) }
                    guard thread.loaded else { throw WorkbenchError("无法载入会话，请重试。") }
                }
                let remaining = 4 - thread.attachments.count
                let files = try await Task.detached(priority: .userInitiated) {
                    try AttachmentReader.prepareAttachments(urls, remaining: remaining)
                }.value
                try await writeDraft(thread, .attach, ["files": files])
            } catch { thread.message = error.localizedDescription }
        }
    }
    func drop(_ board: NSPasteboard) -> Bool {
        guard workspace != nil, !guide else { return false }
        let urls = board.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? []
        let promises = board.readObjects(forClasses: [NSFilePromiseReceiver.self]) as? [NSFilePromiseReceiver] ?? []
        guard !urls.isEmpty || !promises.isEmpty else { return false }
        if current == nil { newThread() }
        guard let c = current, !c.importing else { return false }
        if !urls.isEmpty {
            importFiles(urls, thread: c)
            return true
        }
        c.importing = true
        receiveAttachmentPromises(promises, remaining: 4 - c.attachments.count, thread: c)
        return true
    }
}

final class DropHostingView<Content: View>: NSHostingView<Content> {
    weak var store: Workbench?
    func install(_ store: Workbench) {
        self.store = store
        registerForDraggedTypes([.fileURL] + NSFilePromiseReceiver.readableDraggedTypes.map { .init($0) })
    }
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }
    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }
    override func prepareForDragOperation(_ sender: NSDraggingInfo) -> Bool { true }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        store?.drop(sender.draggingPasteboard) ?? false
    }
}

struct DirectoryAccess: View {
    @EnvironmentObject var store: Workbench
    @Environment(\.dismiss) var dismiss
    @ObservedObject var c: Conversation
    @ViewState private var paths: [String] = []
    @ViewState private var message = ""
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("会话的外部目录").font(.title2.bold())
            Text("仅授权「\(c.title)」列出目录、读取文本、表格和 PDF。原文件保持只读。").foregroundStyle(.secondary)
            List(paths, id: \.self) { path in
                HStack {
                    Text(path).textSelection(.enabled)
                    Spacer()
                    Button("撤销") { update(paths.filter { $0 != path }) }.disabled(!c.canManageDirectories)
                }
            }
            Text(c.canManageDirectories ? "更改在下次发起或恢复任务时生效。" : "任务执行中，暂时无法修改权限。").foregroundStyle(.secondary)
            Text(message).foregroundStyle(.red)
            HStack {
                Button("授权外部目录…") {
                    let picker = NSOpenPanel()
                    picker.canChooseDirectories = true
                    picker.canChooseFiles = false
                    picker.prompt = "授权读取"
                    guard picker.runModal() == .OK, let url = picker.url else { return }
                    let path = url.resolvingSymlinksInPath().path
                    guard let w = store.workspaces.first(where: { $0.id == c.workspace }),
                        path != "/", path != w.path, !path.hasPrefix(w.path + "/")
                    else {
                        message = "请选择工作区外的具体目录。"
                        return
                    }
                    if !paths.contains(path) { update(paths + [path]) }
                }.disabled(!c.canManageDirectories)
                Spacer()
                Button("完成") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }.padding(20).frame(width: 525, height: 330).onAppear { paths = store.directories(c) }
    }
    func update(_ next: [String]) {
        guard c.canManageDirectories, let w = store.workspaces.first(where: { $0.id == c.workspace }) else { return }
        UserDefaults.standard.set(next, forKey: c.directoriesKey + w.path)
        paths = next
        message = ""
    }
}
