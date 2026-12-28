import Foundation

struct PreferenceTarget: Equatable {
    let workspace: String?
    let thread: String
}

func skillSummary(_ description: String) -> String {
    description.components(separatedBy: "```").enumerated()
        .compactMap { $0.offset.isMultiple(of: 2) ? $0.element : nil }
        .joined(separator: " ").split(whereSeparator: \.isWhitespace).joined(separator: " ")
}

func modelDotenvDirectory(for file: URL) throws -> String {
    guard file.isFileURL, file.lastPathComponent == ".env" else {
        throw WorkbenchError("请选择名为 .env 的文件。")
    }
    return file.deletingLastPathComponent().path
}

private func tokenLimit(_ text: String, minimum: Int, label: String) throws -> Int? {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return nil }
    guard let count = Int(trimmed), count >= minimum else {
        throw WorkbenchError("\(label)应为不小于 \(minimum) 的整数。")
    }
    return count
}

struct ModelConnectionDraft {
    var provider = "deepseek"
    var model = "deepseek-flash"
    var baseURL = "https://api.deepseek.com/v1"
    var environment = "DEEPSEEK_API_KEY"
    var alias = ""
    var credential = ""
    var context = ""
    var output = ""
    var makeDefault = true

    mutating func choose(_ value: String) {
        provider = value
        credential = ""
        switch value {
        case "deepseek":
            let preset = Self()
            (model, baseURL, environment) = (preset.model, preset.baseURL, preset.environment)
        case "openai": (model, baseURL, environment) = ("", "https://api.openai.com/v1", "OPENAI_API_KEY")
        case "ollama": (model, baseURL, environment) = ("", "http://127.0.0.1:11434", "")
        default: (model, baseURL, environment) = ("", "", "")
        }
    }

    func fields() throws -> [String: Any] {
        let input = try tokenLimit(context, minimum: 2, label: "上下文上限")
        let maxOutput = try tokenLimit(output, minimum: 1, label: "输出上限")
        var fields: [String: Any] = [
            "provider": provider == "ollama" ? "ollama" : "openai-compatible",
            "model": model, "base_url": baseURL, "alias": alias, "default": makeDefault,
            "context_tokens": input as Any? ?? NSNull(), "output_tokens": maxOutput as Any? ?? NSNull(),
        ]
        if provider != "ollama" {
            fields["api_key_env"] = environment
            fields["credential"] = credential
        }
        return fields
    }
}

struct DefaultModelDraft {
    let model: JSON
    let speeds: [String]
    let efforts: [String]
    var effort: String
    var speed: String
    var context: String
    var compact: String

    init(_ model: JSON, preferred: String) {
        self.model = model
        let choices = model["efforts"].array.map(\.string)
        efforts = choices
        effort = [preferred, "high"].first(where: choices.contains) ?? choices.first ?? ""
        let tiers = model["speed_choices"].array.map(\.string)
        let saved = model["speed"].string
        speed = tiers.contains(saved) ? saved : ""
        speeds = speed.isEmpty ? [""] + tiers : tiers
        context = String(model["context_tokens"].int)
        compact = model["compact_tokens"].isNull ? "" : String(model["compact_tokens"].int)
    }

    func fields() throws -> [String: Any] {
        let output = model["output_tokens"].int
        guard let size = Int(context.trimmingCharacters(in: .whitespacesAndNewlines)),
            size > output, size <= Int32.max
        else {
            throw WorkbenchError("上下文窗口需大于输出上限 \(output)，且不超过 \(Int32.max)。")
        }
        let limit = try tokenLimit(compact, minimum: 0, label: "自动压缩上限")
        if let limit, limit > size - output {
            throw WorkbenchError("自动压缩上限不能超过 \(size - output)，以便为输出预留空间。")
        }
        return [
            "model": model["id"].string, "context_tokens": size,
            "compact_tokens": limit as Any? ?? NSNull(), "speed": speed.isEmpty ? NSNull() : speed as Any,
        ]
    }
}

struct SearchDraft {
    static let names = ["deepseek": "DeepSeek", "brave": "Brave", "tavily": "Tavily"]
    var provider = "deepseek"
    var environment = "DEEPSEEK_SEARCH_KEY"
    var credential = ""

    mutating func choose(_ id: String) {
        provider = id
        credential = ""
        environment =
            ["deepseek": "DEEPSEEK_SEARCH_KEY", "brave": "BRAVE_SEARCH_KEY", "tavily": "TAVILY_API_KEY"][id] ?? ""
    }

    var fields: [String: Any] {
        ["provider": provider, "api_key_env": environment, "credential": credential]
    }
}

struct MCPDraft {
    var name = ""
    var transport = "http"
    var url = ""
    var auth = "oauth"
    var bearer = ""
    var bearerEnv = ""
    var readWrite = false
    var command = ""
    var cwd = ""
    var args = ""
    var environment = ""
    var tools = ""
    var allowAll = false

    var fields: [String: Any] {
        func lines(_ text: String, trimmed: Bool = true) -> [String] {
            text.split(whereSeparator: \.isNewline).map {
                trimmed ? $0.trimmingCharacters(in: .whitespaces) : String($0)
            }.filter { !$0.isEmpty }
        }
        var result: [String: Any] = [
            "name": name, "transport": transport, "tools": allowAll ? [] : lines(tools), "allow_all": allowAll,
        ]
        if transport == "stdio" {
            result["command"] = command
            result["cwd"] = cwd
            result["args"] = lines(args, trimmed: false)
            result["env"] = lines(environment)
        } else {
            result["url"] = url
            result["auth"] = auth
            result["read_write"] = readWrite
            if auth == "keychain" { result["bearer"] = bearer }
            if auth == "env" { result["bearer_env"] = bearerEnv }
        }
        return result
    }
}
