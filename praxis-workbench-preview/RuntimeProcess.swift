import Foundation
import SystemConfiguration

final class RuntimeProcess {
    private let writer = DispatchQueue(label: "local.praxis.workbench.bridge-write")
    private var running: Process?
    private var input: FileHandle?
    private var buffer = Data()
    private let deliver: (String) -> Void
    private let stopped: () -> Void

    init(deliver: @escaping (String) -> Void, stopped: @escaping () -> Void) {
        self.deliver = deliver
        self.stopped = stopped
    }

    func send(_ request: [String: Any], failure: @escaping (Error) -> Void) throws {
        if running?.isRunning != true { try start() }
        guard let input else { throw CocoaError(.fileWriteUnknown) }
        // Keep the UI responsive when a document fills the pipe. Serialize in request order.
        writer.async {
            do {
                var line = try JSONSerialization.data(withJSONObject: request)
                line.append(10)
                try input.write(contentsOf: line)
            } catch {
                DispatchQueue.main.async { failure(error) }
            }
        }
    }

    private func start() throws {
        let bundle = Bundle.main
        guard let resources = bundle.resourceURL,
            let script = bundle.url(forResource: "bridge", withExtension: "py")
        else {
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
        let bootstrap =
            "import runpy,sys; from pathlib import Path; "
            + "sys.argv = sys.argv[1:]; sys.path.insert(0, str(Path(sys.argv[0]).parent)); "
            + "runpy.run_path(sys.argv[0], run_name='__main__')"
        process.arguments = ["-I", "-B", "-u", "-c", bootstrap, script.path]
        process.currentDirectoryURL = resources
        var environment = ProcessInfo.processInfo.environment
        environment.removeValue(forKey: "PYTHONPATH")
        environment.removeValue(forKey: "PYTHONHOME")
        if let settings = SCDynamicStoreCopyProxies(nil) as? [String: Any] {
            Self.applySystemWebProxy(settings, to: &environment)
        }
        process.environment = environment
        process.standardInput = sender
        process.standardOutput = receiver
        process.standardError = FileHandle.nullDevice
        receiver.fileHandleForReading.readabilityHandler = { [weak self, weak process] fd in
            let data = fd.availableData
            if data.isEmpty { fd.readabilityHandler = nil }
            DispatchQueue.main.async { [weak process] in
                guard let self, let process, self.running === process else { return }
                self.receive(data)
            }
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

    static func applySystemWebProxy(_ settings: [String: Any], to environment: inout [String: String]) {
        let explicit = ["PRAXIS_WEB_PROXY", "https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"]
        guard !explicit.contains(where: { environment[$0]?.isEmpty == false }),
            settings[kSCPropNetProxiesHTTPSEnable as String] as? Int == 1,
            let host = (settings[kSCPropNetProxiesHTTPSProxy as String] as? String)?.lowercased(),
            let port = settings[kSCPropNetProxiesHTTPSPort as String] as? Int,
            ["127.0.0.1", "::1", "localhost"].contains(host),
            (1...65535).contains(port)
        else { return }
        let authority = host == "::1" ? "[::1]" : host
        environment["PRAXIS_WEB_PROXY"] = "http://\(authority):\(port)"

        // urllib's bypass list expresses a domain suffix as ".example.com".
        if environment["no_proxy"] == nil, environment["NO_PROXY"] == nil,
            let exceptions = settings[kSCPropNetProxiesExceptionsList as String] as? [String]
        {
            environment["NO_PROXY"] = exceptions.flatMap { $0.split(separator: ",") }.map {
                let entry = $0.trimmingCharacters(in: .whitespaces)
                return entry.hasPrefix("*.") ? String(entry.dropFirst()) : entry
            }.joined(separator: ",")
        }
    }

    private func receive(_ data: Data) {
        buffer.append(data)
        while let end = buffer.firstIndex(of: 10) {
            if let line = String(data: buffer[..<end], encoding: .utf8) { deliver(line) }
            buffer.removeSubrange(...end)
        }
    }

    func disconnect() {
        if let input { writer.async { try? input.close() } }
        input = nil
    }
}
