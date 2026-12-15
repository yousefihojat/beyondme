import Foundation

public enum TextTools {
    /// True when the first letter of the text is Persian, Arabic or Hebrew.
    /// Digits, punctuation and citations like [#2] are skipped.
    public static func isRightToLeft(_ text: String) -> Bool {
        var inCitation = false
        for scalar in text.unicodeScalars {
            if scalar == "[" { inCitation = true; continue }
            if inCitation { if scalar == "]" { inCitation = false }; continue }
            switch scalar.value {
            case 0x0590...0x08FF, 0xFB1D...0xFDFF, 0xFE70...0xFEFF: return true
            default:
                if CharacterSet.letters.contains(scalar) { return false }
            }
        }
        return false
    }

    /// Document numbers cited as [#7] or [#7, #3], in order, without repeats.
    public static func citedDocuments(_ text: String) -> [Int] {
        var result: [Int] = []
        for match in text.matches(of: /\[(#\d+(?:\s*,\s*#\d+)*)\]/) {
            for number in match.1.matches(of: /#(\d+)/) {
                if let id = Int(number.1), !result.contains(id) { result.append(id) }
            }
        }
        return result
    }

    /// Keeps a left-to-right piece such as "[#2]" or "#2" in reading order inside
    /// Persian text (Unicode left-to-right isolate).
    public static func isolatedLTR(_ text: String) -> String {
        "\u{2066}" + text + "\u{2069}"
    }

    /// Prepares model output for inline Markdown rendering: "- " and "* " list
    /// markers become bullets, headings become bold lines, and citations keep
    /// their reading order in right-to-left text.
    public static func displayMarkdown(_ text: String) -> String {
        let isolated = text.replacing(/\[#\d+(?:\s*,\s*#\d+)*\]/) { isolatedLTR(String($0.output)) }
        return isolated.split(separator: "\n", omittingEmptySubsequences: false).map { line -> String in
            let indent = line.prefix { $0 == " " }
            let rest = line.dropFirst(indent.count)
            if rest.hasPrefix("- ") || rest.hasPrefix("* ") {
                return indent + "• " + rest.dropFirst(2)
            }
            if let heading = rest.firstMatch(of: /^#{1,6}\s+(.*)$/) {
                return indent + "**" + heading.1 + "**"
            }
            return String(line)
        }.joined(separator: "\n")
    }

    /// The answer as an attributed string (bold, italic, code), keeping line breaks.
    /// Links are removed: an answer can quote document text, and a document must
    /// not be able to put a clickable web address into the app.
    public static func attributed(_ text: String) -> AttributedString {
        let prepared = displayMarkdown(text)
        let options = AttributedString.MarkdownParsingOptions(
            allowsExtendedAttributes: false, interpretedSyntax: .inlineOnlyPreservingWhitespace,
            failurePolicy: .returnPartiallyParsedIfPossible)
        var result = (try? AttributedString(markdown: prepared, options: options)) ?? AttributedString(text)
        for run in result.runs where run.link != nil {
            result[run.range].link = nil
        }
        return result
    }
}
