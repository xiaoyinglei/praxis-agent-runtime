import Foundation

func testPreferences() throws {
    let pending = PreferenceTarget(workspace: "/a", thread: "same")
    precondition(pending != PreferenceTarget(workspace: "/b", thread: "same"))
    precondition(pending != PreferenceTarget(workspace: "/a", thread: "other"))
    precondition(skillSummary("before ```code```\n after ```more``` text") == "before after text")
    precondition(skillSummary("```code``` visible ```unclosed") == "visible")

    let directory = try modelDotenvDirectory(for: URL(fileURLWithPath: "/sample/.env"))
    precondition(directory == "/sample")
    precondition((try? modelDotenvDirectory(for: URL(fileURLWithPath: "/sample/.env.local"))) == nil)

    var connection = ModelConnectionDraft()
    var request = try connection.fields()
    precondition(request["provider"] as? String == "openai-compatible")
    precondition(request["api_key_env"] as? String == "DEEPSEEK_API_KEY")
    precondition(request["context_tokens"] is NSNull)
    connection.credential = "placeholder"
    connection.choose("ollama")
    precondition(connection.credential.isEmpty && connection.model.isEmpty)
    connection.model = "local"
    connection.output = "12"
    request = try connection.fields()
    precondition(request["provider"] as? String == "ollama")
    precondition(request["output_tokens"] as? Int == 12)
    precondition(request["credential"] == nil && request["api_key_env"] == nil)
    connection.output = "-1"
    precondition((try? connection.fields()) == nil)
    connection.choose("openai")
    precondition(connection.environment == "OPENAI_API_KEY")

    var search = SearchDraft()
    search.credential = "placeholder"
    search.choose("brave")
    precondition(search.credential.isEmpty && search.fields["api_key_env"] as? String == "BRAVE_SEARCH_KEY")

    let model = JSON(
        [
            "id": "local", "output_tokens": 30, "context_tokens": 100,
            "speed_choices": ["default", "priority"], "efforts": ["low", "high"],
        ] as [String: Any])
    var defaults = DefaultModelDraft(model, preferred: "max")
    request = try defaults.fields()
    precondition(defaults.effort == "high")
    precondition(request["speed"] is NSNull && request["compact_tokens"] is NSNull)
    defaults.compact = "0"
    defaults.speed = "priority"
    request = try defaults.fields()
    precondition(request["compact_tokens"] as? Int == 0 && request["speed"] as? String == "priority")
    defaults.compact = "71"
    precondition((try? defaults.fields()) == nil)
    defaults.compact = ""
    defaults.context = "30"
    precondition((try? defaults.fields()) == nil)

    var mcp = MCPDraft()
    mcp.name = "example"
    mcp.bearer = "placeholder"
    mcp.url = "https://example.org/mcp"
    mcp.tools = " tool1 \r\n\n tool2"
    mcp.bearerEnv = "REF"
    precondition(mcp.fields["bearer"] == nil && mcp.fields["bearer_env"] == nil)
    mcp.auth = "keychain"
    precondition(mcp.fields["bearer"] as? String == "placeholder" && mcp.fields["bearer_env"] == nil)
    mcp.auth = "env"
    precondition(mcp.fields["bearer"] == nil && mcp.fields["bearer_env"] as? String == "REF")
    mcp.transport = "stdio"
    mcp.args = "--one\r\n  a b \n"
    mcp.environment = " TEST=${REF} \n\n"
    request = mcp.fields
    precondition(request["bearer"] == nil && request["auth"] == nil && request["url"] == nil)
    precondition(request["tools"] as? [String] == ["tool1", "tool2"])
    precondition(request["args"] as? [String] == ["--one", "  a b "])
    precondition(request["env"] as? [String] == ["TEST=${REF}"])
    precondition(JSONSerialization.isValidJSONObject(request))
    mcp.allowAll = true
    precondition(mcp.fields["tools"] as? [String] == [] && mcp.fields["allow_all"] as? Bool == true)
}
