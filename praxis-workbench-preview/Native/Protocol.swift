import Foundation

// Payload fields vary by tool and provider. Decode stable records at the boundary,
// keeping unknown fields available in the evidence inspector.
struct JSON {
    let raw: Any
    init(_ raw: Any = NSNull()) { self.raw = raw }
    var isNull: Bool { raw is NSNull }
    var string: String { raw as? String ?? "" }
    var bool: Bool { raw as? Bool ?? false }
    var int: Int { raw as? Int ?? 0 }
    var double: Double { raw as? Double ?? 0 }
    var array: [JSON] { (raw as? [Any] ?? []).map(JSON.init) }
    var object: [String: JSON] { (raw as? [String: Any] ?? [:]).mapValues(JSON.init) }
    subscript(_ key: String) -> JSON { JSON((raw as? [String: Any])?[key] ?? NSNull()) }
    var pretty: String {
        guard
            let data = try? JSONSerialization.data(
                withJSONObject: raw, options: [.fragmentsAllowed, .prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        else { return "" }
        return String(decoding: data, as: UTF8.self)
    }
}

struct WorkbenchError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct Record: Identifiable {
    let id: Int
    let kind, turn, identity: String
    let time: Date
    let payload: JSON
    let check, verification: String
    var verificationTitle: String? {
        guard !check.isEmpty else { return nil }
        let status =
            ["passed": "通过", "failed": "未通过", "pending": "待验证"][verification]
            ?? (payload["status"].string == "denied" ? "未执行" : "结果未知")
        let code = payload["evidence"]["exit_code"].raw as? Int
        return check + " · " + status + (code.map { " · 退出码 \($0)" } ?? "")
    }
    var approvalPreview: String {
        let args = payload["input"]
        let exact = [
            "write": args["content"], "apply_patch": args["patch"], "bash": args["command"],
            "verify_changes": payload["command_preview"],
        ][tool]
        return exact?.raw as? String ?? args.pretty
    }
    init(_ value: JSON) {
        id = value["seq"].int
        identity = value["id"].string
        turn = value["turn"].string
        kind = value["kind"].string
        time = Date(timeIntervalSince1970: value["at"].double)
        payload = value["payload"]
        if kind == "tool_result" && payload["name"].string == "verify_changes" && value["check"].isNull {
            check = payload["evidence"]["check"].raw as? String ?? "快照检查"
            let status = payload["status"].string
            let exitCode = payload["evidence"]["exit_code"].raw as? Int
            verification = status == "denied" ? "" : (status == "ok" && exitCode == 0 ? "passed" : "failed")
        } else {
            check = value["check"].string
            verification = value["verification"].string
        }
    }
    var text: String { payload["text"].string.isEmpty ? payload["content"].string : payload["text"].string }
    var tool: String { payload["name"].string }
    var errorCode: String { payload["error"]["code"].string }
    var title: String {
        if !tool.isEmpty { return tool }
        if kind == "model_attempt" && payload["outcome"].string == "failed" {
            let failure = payload["kind"].string
            return failure == "rate_limited" ? "模型请求受限" : "模型请求失败 · " + failure
        }
        return [
            "model_response": "模型回复", "turn_status": "轮次状态", "model_attempt": "模型请求",
            "user_message": "用户消息", "summary": "上下文整理", "approval_review": "自动审查",
            "approval_decision": "审批结果", "steering": "补充说明",
        ][kind] ?? kind
    }
}

struct Usage {
    let input, output: Int
    let cache: Int?
    let source: String
    func sourceLabel(model: String) -> String {
        if model == "scripted" { return "测试适配器 · 样例" }
        return ["provider": "供应商返回", "estimated": "本地估算"][source] ?? "来源未记录"
    }
    var estimated: Bool { source == "estimated" }
    init?(_ p: JSON) {
        guard let i = p["input_tokens"].raw as? Int, let o = p["output_tokens"].raw as? Int, i >= 0, o >= 0 else {
            return nil
        }
        input = i
        output = o
        source = p["source"].string
        if p["source"].string == "provider", let c = p["cached_input_tokens"].raw as? Int,
            (0...i).contains(c), p["cache_reported"].bool || (p["cache_reported"].isNull && c > 0)
        {
            cache = c
        } else {
            cache = nil
        }
    }
}

enum Operation: String {
    case workspace, models, view, draft, attach, detach, submit, mode, cancel, decide, resume, verify, artifact, diff
    case turnDiff = "turn_diff"
}

@MainActor final class RuntimeClient {
    var event: (JSON) -> Void = { _ in }
    var disconnected: () -> Void = {}
    private var serial = 0
    private var waiting: [Int: CheckedContinuation<JSON, Error>] = [:]
    private var timers: [Int: Task<Void, Never>] = [:]
    private lazy var process = RuntimeProcess(
        deliver: { [weak self] line in self?.receive(line) },
        stopped: { [weak self] in self?.stop() })
    func send(_ op: String, _ fields: [String: Any]) async throws -> JSON {
        serial += 1
        let id = serial
        var packet = fields
        packet["op"] = op
        packet["id"] = id
        return try await withCheckedThrowingContinuation { continuation in
            waiting[id] = continuation
            let seconds: UInt64 =
                [
                    "mcp-login", "mcp-reconnect", "model-check", "model-check-existing", "plugin-install", "host-start",
                    "search-check", "git-fetch", "git-push", "git-pull", "git-commit",
                ].contains(op) ? 210 : 30
            timers[id] = Task { [weak self] in
                do { try await Task.sleep(nanoseconds: seconds * 1_000_000_000) } catch { return }
                self?.finish(id, .failure(WorkbenchError("本机 Praxis 响应超时，请检查任务状态。")))
            }
            do { try process.send(packet) { [weak self] error in self?.finish(id, .failure(error)) } } catch {
                finish(id, .failure(error))
            }
        }
    }

    private func receive(_ line: String) {
        guard let object = try? JSONSerialization.jsonObject(with: Data(line.utf8)) else { return }
        let packet = JSON(object)
        if let id = packet["id"].raw as? Int {
            if let message = packet["error"].raw as? String {
                finish(id, .failure(WorkbenchError(message)))
            } else {
                finish(id, .success(packet["result"]))
            }
        } else {
            event(packet)
        }
    }
    private func finish(_ id: Int, _ result: Result<JSON, Error>) {
        timers.removeValue(forKey: id)?.cancel()
        waiting.removeValue(forKey: id)?.resume(with: result)
    }
    private func stop() {
        for id in Array(waiting.keys) { finish(id, .failure(WorkbenchError("本机 Praxis 已断开。"))) }
        disconnected()
    }
    func disconnect() { process.disconnect() }
}
