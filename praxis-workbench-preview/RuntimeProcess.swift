import Foundation

final class RuntimeProcess {
    private var running: Process?
    private var input: FileHandle?
    private var buffer = Data()
    private let deliver: (String) -> Void
    private let stopped: () -> Void

    init(deliver: @escaping (String) -> Void, stopped: @escaping () -> Void) {
        self.deliver = deliver
        self.stopped = stopped
    }

    func send(_ request: [String: Any]) throws {
        if running?.isRunning != true { try start() }
        var line = try JSONSerialization.data(withJSONObject: request)
        line.append(10)
        guard let input else { throw CocoaError(.fileWriteUnknown) }
        try input.write(contentsOf: line)
    }

    private func start() throws {
        let bundle = Bundle.main
        guard let resources = bundle.resourceURL,
              let script = bundle.url(forResource: "bridge", withExtension: "py") else {
            throw CocoaError(.fileNoSuchFile)
        }
        let python = resources.appendingPathComponent("praxis/python/bin/python3")
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            throw CocoaError(.fileNoSuchFile)
        }
        let process = Process()
        let sender = Pipe()
        let receiver = Pipe()
        process.executableURL = python
        let bootstrap = "import runpy,sys; from pathlib import Path; " +
            "sys.argv = sys.argv[1:]; sys.path.insert(0, str(Path(sys.argv[0]).parent)); " +
            "runpy.run_path(sys.argv[0], run_name='__main__')"
        process.arguments = ["-I", "-B", "-u", "-c", bootstrap, script.path]
        process.currentDirectoryURL = resources
        var environment = ProcessInfo.processInfo.environment
        environment.removeValue(forKey: "PYTHONPATH")
        environment.removeValue(forKey: "PYTHONHOME")
        process.environment = environment
        process.standardInput = sender
        process.standardOutput = receiver
        process.standardError = FileHandle.nullDevice
        receiver.fileHandleForReading.readabilityHandler = { [weak self] fd in
            let data = fd.availableData
            if data.isEmpty { fd.readabilityHandler = nil }
            DispatchQueue.main.async { self?.receive(data) }
        }
        process.terminationHandler = { [weak self] process in
            DispatchQueue.main.async {
                guard let self, self.running === process else { return }
                self.input = nil
                self.running = nil
                self.stopped()
            }
        }
        try process.run()
        buffer.removeAll()
        running = process
        input = sender.fileHandleForWriting
    }

    private func receive(_ data: Data) {
        buffer.append(data)
        while let end = buffer.firstIndex(of: 10) {
            if let line = String(data: buffer[..<end], encoding: .utf8) { deliver(line) }
            buffer.removeSubrange(...end)
        }
    }

    func disconnect() {
        try? input?.close()
        input = nil
    }
}
