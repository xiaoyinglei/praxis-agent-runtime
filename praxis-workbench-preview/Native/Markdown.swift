import SwiftUI

struct CopyButton: View {
    var text: String
    @ViewState private var copied = false
    var body: some View {
        Button {
            NSPasteboard.general.clearContents()
            copied = NSPasteboard.general.setString(text, forType: .string)
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.3) { copied = false }
        } label: {
            Label(copied ? "已复制" : "复制", systemImage: copied ? "checkmark" : "doc.on.doc")
        }
        .buttonStyle(.borderless).font(.caption)
    }
}

struct CodeBlock: View {
    let label: String
    let text: String
    var highlight = false
    private var styled: AttributedString {
        var result = AttributedString(text)
        guard highlight && text.utf8.count < 50000 else { return result }
        let pattern =
            #""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|//[^\n]*|#[^\n]*|\b(func|struct|class|let|var|import|from|def|return|if|else|async|await|for|while|in|const|function|true|false|True|False|null|None)\b"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return result }
        for match in regex.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
            guard let r = Range(match.range, in: text), let a = AttributedString.Index(r.lowerBound, within: result),
                let b = AttributedString.Index(r.upperBound, within: result)
            else { continue }
            let color: Color
            switch text[r].first {
            case "#", "/": color = .secondary
            case "\"", "'": color = Color(nsColor: .systemRed)
            default: color = .purple
            }
            result[a..<b].foregroundColor = color
        }
        return result
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack {
                Text(label).font(.caption.bold())
                Spacer()
                CopyButton(text: text)
            }
            Divider()
            ScrollView(.horizontal) {
                Text(styled).font(.system(size: 12, design: .monospaced)).fixedSize().textSelection(.enabled)
            }
        }.padding(10).background(.quaternary.opacity(0.55), in: RoundedRectangle(cornerRadius: 9))
    }
}

private func inlineText(_ source: String) -> Text {
    if let value = try? AttributedString(
        markdown: source, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))
    {
        return Text(value)
    }
    return Text(verbatim: source)
}

struct MarkdownMessage: View {
    let item: Record
    var body: some View {
        let blocks = item.payload["blocks"].array
        VStack(alignment: .leading, spacing: 9) {
            if blocks.isEmpty { Text(verbatim: item.text) }
            ForEach(blocks.indices, id: \.self) { index in
                let block = blocks[index]
                switch block["kind"].string {
                case "divider": Divider()
                case "code":
                    CodeBlock(
                        label: block["language"].string.isEmpty ? "代码" : block["language"].string,
                        text: block["text"].string, highlight: true)
                case "table":
                    ScrollView(.horizontal) {
                        let rows = block["rows"].array
                        Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 8) {
                            ForEach(rows.indices, id: \.self) { i in
                                let cells = rows[i].array
                                GridRow {
                                    ForEach(cells.indices, id: \.self) { j in
                                        inlineText(cells[j].string).fontWeight(i == 0 ? .semibold : .regular)
                                    }
                                }
                                Divider()
                            }
                        }.padding(8)
                    }
                default:
                    let level = block["heading"].int
                    HStack(alignment: .top) {
                        if block["quote"].int > 0 { Capsule().fill(.tertiary).frame(width: 3) }
                        if !block["marker"].string.isEmpty { Text(block["marker"].string) }
                        inlineText(block["text"].string)
                            .font(level == 0 ? .system(size: 14) : level == 1 ? .title2.bold() : .headline)
                            .lineSpacing(4)
                    }.padding(.leading, CGFloat(block["indent"].int) * 10)
                }
            }
        }
        .environment(
            \.openURL,
            OpenURLAction { url in
                guard let scheme = url.scheme?.lowercased(), ["https", "http"].contains(scheme), url.host != nil else {
                    return .discarded
                }
                return .systemAction
            }
        ).textSelection(.enabled)
    }
}
