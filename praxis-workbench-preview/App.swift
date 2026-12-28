import AppKit
import Combine
import SwiftUI

@MainActor final class ApplicationDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var window: NSWindow?
    private var settingsWindow: NSWindow?
    private var subscriptions: Set<AnyCancellable> = []
    private var hasThread: Bool { store.current != nil }
    private lazy var store: Workbench = {
        let args = ProcessInfo.processInfo.arguments
        let location = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Praxis Workbench/window-state.json")
        if let index = args.firstIndex(of: "--state"), index + 1 < args.count {
            return Workbench(stateURL: URL(fileURLWithPath: args[index + 1]))
        }
        return Workbench(stateURL: location)
    }()

    func applicationDidFinishLaunching(_ notification: Notification) {
        installMenus()
        NSApp.applicationIconImage = Self.appIcon()
        let screen = NSScreen.main?.visibleFrame.size ?? NSSize(width: 1440, height: 900)
        let frame = NSRect(
            x: 0, y: 0, width: min(1280, max(720, screen.width - 64)), height: min(820, max(480, screen.height - 110)))
        let main = NSWindow(
            contentRect: frame, styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered, defer: false)
        main.isReleasedWhenClosed = false
        main.title = "Praxis"
        let toolbar = NSToolbar(identifier: "PraxisWorkspace")
        toolbar.delegate = self
        toolbar.displayMode = .iconOnly
        main.toolbarStyle = .unified
        main.toolbar = toolbar
        let host = DropHostingView(rootView: WorkspaceRoot().environmentObject(store))
        host.install(store)
        main.contentView = host
        main.contentMinSize = NSSize(width: 720, height: 480)
        main.setContentSize(frame.size)
        main.center()
        if !CommandLine.arguments.contains("--state") { main.setFrameAutosaveName("PraxisWorkspace") }
        window = main
        store.showMain = { [weak self] in self?.showWorkbench(nil) }
        store.showPreferences = { [weak self] in self?.openPreferences() }
        store.closePreferences = { [weak self] in self?.settingsWindow?.close() }
        store.objectWillChange.receive(on: DispatchQueue.main).sink { [weak self] in self?.updateTitle() }.store(
            in: &subscriptions)
        updateTitle()
        showWorkbench(nil)
        NSApp.activate(ignoringOtherApps: true)
        Task {
            await store.start()
            let args = CommandLine.arguments
            if let position = args.firstIndex(of: "--capture"), position + 1 < args.count {
                var delay = 0.7
                if let i = args.firstIndex(of: "--capture-delay"), i + 1 < args.count,
                    let value = Double(args[i + 1]), (0...3600).contains(value)
                {
                    delay = value
                }
                do {
                    try await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
                    try captureContent(main, to: URL(fileURLWithPath: args[position + 1]))
                } catch {
                    FileHandle.standardError.write(Data("窗口导出失败，\(error.localizedDescription)\n".utf8))
                    store.stop()
                    exit(1)
                }
                NSApp.terminate(nil)
                return
            }
            #if ACCEPTANCE
                await runAcceptance(store, main)
            #endif
        }
    }
    private func updateTitle() {
        window?.title = store.guide ? "欢迎使用 Praxis" : store.current?.title ?? "Praxis"
        window?.subtitle = store.guide ? "" : store.workspace?.title ?? ""
        window?.toolbar?.validateVisibleItems()
    }
    private func openPreferences() {
        if let panel = settingsWindow {
            panel.makeKeyAndOrderFront(nil)
            return
        }
        let panel = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 860, height: 640), styleMask: [.titled, .closable, .resizable],
            backing: .buffered, defer: false)
        panel.title = "Praxis 设置"
        panel.isReleasedWhenClosed = false
        panel.delegate = self
        panel.contentViewController = NSHostingController(
            rootView: PreferencesView().environmentObject(store).background(Color(nsColor: .windowBackgroundColor)))
        panel.contentMinSize = NSSize(width: 720, height: 490)
        panel.setContentSize(NSSize(width: 860, height: 640))
        panel.center()
        panel.setFrameAutosaveName("PraxisPreferences")
        settingsWindow = panel
        panel.makeKeyAndOrderFront(nil)
    }
    func windowWillClose(_ notification: Notification) {
        if let panel = notification.object as? NSWindow, panel === settingsWindow {
            settingsWindow = nil
            store.save()
        }
    }
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag { showWorkbench(nil) }
        return true
    }
    func applicationWillTerminate(_ notification: Notification) { store.stop() }
    @objc private func showWorkbench(_ sender: Any?) { window?.makeKeyAndOrderFront(nil) }
    private func canRun(_ name: String) -> Bool {
        if window?.attachedSheet != nil || settingsWindow?.attachedSheet != nil { return false }
        if name.hasPrefix("settings") { return true }
        if store.guide { return false }
        return hasThread || !["inspector", "overview", "changes", "usage", "compose"].contains(name)
    }
    @objc private func runCommand(_ sender: AnyObject) {
        let name =
            (sender as? NSMenuItem)?.representedObject as? String ?? (sender as? NSToolbarItem)?.itemIdentifier.rawValue
        guard let name, canRun(name) else { return }
        if name == "settings.start" {
            store.showGuide()
            return
        }
        if name == "settings" {
            store.preferences("general")
            return
        }
        if name.hasPrefix("settings.") {
            store.preferences(String(name.dropFirst(9)))
            return
        }
        showWorkbench(nil)
        switch name {
        case "new": store.newThread()
        case "open": store.openWorkspace()
        case "find":
            store.sidebarHidden = false
            store.searchFocus = UUID()
        case "compose": store.current?.focus = UUID()
        case "sidebar": store.sidebarHidden.toggle()
        case "inspector": store.current?.inspector.toggle()
        case "overview": store.inspect(.overview)
        case "changes": store.inspect(.changes)
        case "usage": store.inspect(.usage)
        default: return
        }
        store.save()
    }

    private func installMenus() {
        let menu = NSMenu()
        NSApp.mainMenu = menu
        func group(_ title: String) -> NSMenu {
            let submenu = NSMenu(title: title)
            menu.addItem(withTitle: title, action: nil, keyEquivalent: "").submenu = submenu
            return submenu
        }
        func command(
            _ menu: NSMenu, _ title: String, _ name: String, _ key: String = "",
            _ modifiers: NSEvent.ModifierFlags = .command
        ) {
            let item = menu.addItem(withTitle: title, action: #selector(runCommand(_:)), keyEquivalent: key)
            item.keyEquivalentModifierMask = modifiers
            item.representedObject = name
            item.target = self
        }

        let app = group("Praxis")
        app.addItem(
            withTitle: "关于 Praxis", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: ""
        )
        app.addItem(.separator())
        command(app, "设置…", "settings", ",")
        app.addItem(.separator())
        let services = NSMenu(title: "服务")
        app.addItem(withTitle: "服务", action: nil, keyEquivalent: "").submenu = services
        NSApp.servicesMenu = services
        app.addItem(.separator())
        app.addItem(withTitle: "隐藏 Praxis", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: "隐藏其他", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
            .keyEquivalentModifierMask = [.command, .option]
        app.addItem(withTitle: "全部显示", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "退出 Praxis", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

        let file = group("文件")
        command(file, "新建任务", "new", "n")
        command(file, "打开工作区…", "open", "o")
        file.addItem(.separator())
        file.addItem(withTitle: "关闭", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")

        let edit = group("编辑")
        for (title, action, key) in [
            ("撤销", "undo:", "z"), ("重做", "redo:", "Z"),
            ("剪切", "cut:", "x"), ("复制", "copy:", "c"), ("粘贴", "paste:", "v"), ("全选", "selectAll:", "a"),
        ] {
            if key == "x" { edit.addItem(.separator()) }
            edit.addItem(withTitle: title, action: NSSelectorFromString(action), keyEquivalent: key)
        }
        edit.addItem(.separator())
        command(edit, "搜索会话", "find", "f")
        command(edit, "聚焦输入框", "compose", "l")

        let view = group("显示")
        command(view, "切换侧边栏", "sidebar", "s", [.command, .control])
        command(view, "切换检查台", "inspector", "i", [.command, .option])
        view.addItem(.separator())
        command(view, "任务概览", "overview", "1")
        command(view, "文件变更", "changes", "2")
        command(view, "本轮用量", "usage", "3")
        view.addItem(.separator())
        view.addItem(withTitle: "切换全屏", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
            .keyEquivalentModifierMask = [.command, .control]

        let git = group("Git")
        command(git, "仓库与分支…", "settings.git", "g", [.command, .option])
        command(git, "查看文件变更", "changes")
        git.addItem(.separator())
        command(git, "GitHub 账号与远程仓库…", "settings.git")
        command(git, "GitHub MCP…", "settings.mcp")
        let tools = group("工具")
        for (title, page) in [
            ("工作区记忆…", "memory"), ("模型连接…", "models"), ("执行与审批…", "execution"), ("工作区用量…", "usage"),
            ("插件…", "plugins"), ("MCP 连接…", "mcp"), ("Skills…", "skills"), ("浏览器…", "browser"),
        ] {
            if page == "plugins" { tools.addItem(.separator()) }
            command(tools, title, "settings." + page)
        }
        let windows = group("窗口")
        NSApp.windowsMenu = windows
        windows.addItem(withTitle: "最小化", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windows.addItem(withTitle: "缩放", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        windows.addItem(.separator())
        windows.addItem(withTitle: "显示工作台", action: #selector(showWorkbench(_:)), keyEquivalent: "0").target = self
        let help = group("帮助")
        command(help, "欢迎使用 Praxis", "settings.start")
        command(help, "键盘快捷键", "settings.shortcuts", "/", [.command, .shift])
        NSApp.helpMenu = help
    }

    static func appIcon() -> NSImage {
        NSImage(size: NSSize(width: 128, height: 128), flipped: false) { _ in
            let tile = NSBezierPath(roundedRect: NSRect(x: 9, y: 9, width: 110, height: 110), xRadius: 25, yRadius: 25)
            NSGradient(
                starting: NSColor(srgbRed: 0.20, green: 0.71, blue: 1, alpha: 1),
                ending: NSColor(srgbRed: 0.15, green: 0.25, blue: 0.90, alpha: 1))?.draw(in: tile, angle: -65)
            let mark = NSBezierPath()
            mark.lineWidth = 7
            mark.lineCapStyle = .round
            mark.lineJoinStyle = .round
            for (x, y, h, v) in [(34.0, 34.0, 15.0, 15.0), (94, 34, -15, 15), (34, 94, 15, -15), (94, 94, -15, -15)] {
                mark.move(to: NSPoint(x: x + h, y: y))
                mark.line(to: NSPoint(x: x, y: y))
                mark.line(to: NSPoint(x: x, y: y + v))
            }
            NSColor.white.set()
            mark.stroke()
            NSBezierPath(roundedRect: NSRect(x: 57, y: 57, width: 14, height: 14), xRadius: 3, yRadius: 3).fill()
            return true
        }
    }
}

extension ApplicationDelegate: NSToolbarDelegate, NSToolbarItemValidation, NSMenuItemValidation {
    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        guard let name = item.representedObject as? String else { return true }
        return canRun(name)
    }

    func validateToolbarItem(_ item: NSToolbarItem) -> Bool {
        canRun(item.itemIdentifier.rawValue)
    }

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        let leading = ["sidebar", "open", "new"]
        let trailing = ["settings", "inspector"]
        return leading.map { .init($0) } + [.flexibleSpace] + trailing.map { .init($0) }
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar)
    }

    func toolbar(
        _ toolbar: NSToolbar, itemForItemIdentifier id: NSToolbarItem.Identifier,
        willBeInsertedIntoToolbar flag: Bool
    ) -> NSToolbarItem? {
        let options = [
            "sidebar": ("侧边栏", "sidebar.left", "切换侧边栏  ⌃⌘S"),
            "open": ("打开工作区", "folder", "打开工作区  ⌘O"),
            "new": ("新建任务", "square.and.pencil", "新建任务  ⌘N"),
            "settings": ("设置", "gearshape", "设置  ⌘,"),
            "inspector": ("检查台", "sidebar.right", "切换检查台  ⌥⌘I"),
        ]
        guard let (label, symbol, hint) = options[id.rawValue] else { return nil }
        let item = NSToolbarItem(itemIdentifier: id)
        item.label = label
        item.toolTip = hint
        item.image = NSImage(systemSymbolName: symbol, accessibilityDescription: label)
        item.target = self
        item.action = #selector(runCommand(_:))
        return item
    }
}

@main @MainActor
struct PraxisWorkbenchApplication {
    static func main() {
        let app = NSApplication.shared
        if CommandLine.arguments.count == 3, CommandLine.arguments[1] == "--render-icon" {
            let original = ApplicationDelegate.appIcon()
            let image = NSImage(size: NSSize(width: 1024, height: 1024), flipped: false) { rect in
                original.draw(in: rect)
                return true
            }
            guard let tiff = image.tiffRepresentation,
                let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:])
            else {
                exit(1)
            }
            do { try png.write(to: URL(fileURLWithPath: CommandLine.arguments[2])) } catch { exit(1) }
            return
        }
        let delegate = ApplicationDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        withExtendedLifetime(delegate) { app.run() }
    }
}

@MainActor func captureContent(_ target: NSWindow, to destination: URL) throws {
    guard let view = target.contentView, let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else {
        throw CocoaError(.fileWriteUnknown)
    }
    view.cacheDisplay(in: view.bounds, to: bitmap)
    guard let png = bitmap.representation(using: .png, properties: [:]) else { throw CocoaError(.fileWriteUnknown) }
    try png.write(to: destination, options: .atomic)
}
